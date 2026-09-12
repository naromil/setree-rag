#include "setr/maintain/maintenance_pass.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "detail/persist.hpp"
#include "setr/core/faithfulness.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/tree_walk.hpp"
#include "setr/maintain/incremental_rebuild.hpp"
#include "setr/maintain/summarize_draft.hpp"
#include "setr/maintain/thread_pool.hpp"
#include "setr/store/sqlite_tree_store.hpp"

namespace setr::maintain {

using namespace setr::maintain::detail;

namespace {

using setr::core::Calibration;
using setr::core::Node;
using setr::core::NodeId;
using setr::core::Tree;

// One post-order DFS bucketing every INTERNAL node by depth, each depth's list in
// the exact post-order visit order of the legacy recursive walk — so processing
// levels deepest-first and committing each level's nodes in list order reproduces
// the sequential pass's commit sequence and every intermediate whole-tree DP
// bit-for-bit. Leaves are skipped (never re-summarized).
void collect_internal_nodes_by_depth(const Tree &tree, NodeId P,
                                     std::vector<std::vector<NodeId>> &nodes_by_depth,
                                     std::size_t depth) {
    const Node &p = tree.node(P);
    if (p.is_leaf) {
        return;
    }
    for (const NodeId child : tree.children(P)) {
        collect_internal_nodes_by_depth(tree, child, nodes_by_depth, depth + 1);
    }
    if (nodes_by_depth.size() <= depth) {
        nodes_by_depth.resize(depth + 1);
    }
    nodes_by_depth[depth].push_back(P);
}

// The ADR-0003 DP preconditions, checked over the reachable arena BEFORE this
// pass mutates anything. `compute_fidelity_loss` (fidelity.cpp's dp_walk) throws
// std::logic_error when a reachable internal node has no children, when an
// internal node's own_embedding is unset or of the wrong dimension, or when any
// child's own_embedding has the wrong dimension. The level-end DP below runs
// AFTER the commits, so a tree violating them would abort the pass with the
// arena already written — and `run_maintenance_pass` persists only on a normal
// return, which would leave memory ahead of the database. Checking first turns
// that into a failure BEFORE the first mutation, when nothing has changed yet.
// The check mirrors dp_walk's own conditions exactly (children's dimensions are
// checked by their parent, an internal node's own by itself, and a leaf root
// like dp_walk is not inspected) so it can never reject a tree the DP accepts.
void require_dp_ready(const Tree &tree, NodeId id, std::size_t d_emb) {
    const Node &node = tree.node(id);
    if (!node.is_leaf) {
        if (node.child_ids.empty()) {
            throw std::logic_error(
                "re_summarize_faithfulness_pass: internal node id=" + std::to_string(id) +
                " has no children (compute_fidelity_loss would reject it)");
        }
        if (node.own_embedding.values.size() != d_emb) {
            throw std::logic_error(
                "re_summarize_faithfulness_pass: internal node id=" + std::to_string(id) +
                " own_embedding dimension " + std::to_string(node.own_embedding.values.size()) +
                " != d_emb=" + std::to_string(d_emb) + " (compute_fidelity_loss would reject it)");
        }
    }
    for (const NodeId child : node.child_ids) {
        if (tree.node(child).own_embedding.values.size() != d_emb) {
            throw std::logic_error(
                "re_summarize_faithfulness_pass: child id=" + std::to_string(child) +
                " own_embedding dimension " +
                std::to_string(tree.node(child).own_embedding.values.size()) +
                " != d_emb=" + std::to_string(d_emb) + " (compute_fidelity_loss would reject it)");
        }
        require_dp_ready(tree, child, d_emb);
    }
}

// The re-summarization trigger. Structural completeness (empty text or unset
// own_embedding) ALWAYS qualifies: filling the rebuild's Empty nodes is this
// pass's job, so it never skips them. The faithfulness criterion sits behind
// MaintainOptions::faithfulness_gate_enabled (default false — a deliberate
// TEMPORARY bypass, user-requested): disabled, this returns right after the
// completeness check and never computes faithfulness nor reads the threshold;
// enabled, it additionally qualifies unknown faithfulness (empty or r<1e-6) and
// faithfulness < threshold, byte-identical to the legacy per-node check.
bool needs_resummarize(const Node &cur, const MaintainOptions &opts) {
    if (cur.text.empty() || cur.own_embedding.values.empty()) {
        return true;
    }
    if (!opts.faithfulness_gate_enabled) {
        return false;
    }
    const std::optional<int> faith =
        setr::core::compute_faithfulness(cur.own_embedding, cur.fidelity);
    if (!faith.has_value()) {
        return true;
    }
    return *faith < opts.faithfulness_threshold;
}

// The two-phase drain shared by the HierarchyState overloads: incremental
// rebuild + faithfulness re-summarization + stats. Persistence is NOT handled
// here — the overloads differ (the Sqlite overload saves directly, the generic
// one dispatches on the store type).
MaintainPassResult run_two_phase(Tree &tree, const setr::core::Embedder &embedder,
                                 const TargetLLM &llm, HierarchyState &hierarchy,
                                 const Calibration &cal, const MaintainOptions &opts) {
    MaintainPassResult result;
    const std::size_t d_emb = embedder.dim();
    auto rebuild = incremental_rebuild(tree, hierarchy, embedder, opts, d_emb);
    result.levels_rebuilt = rebuild.levels_rebuilt;
    result.parents_created = rebuild.parents_created;
    result.wrappers_created = rebuild.wrappers_created;
    result.empty_nodes = rebuild.empty_nodes;
    result.reused_nodes = rebuild.reused_nodes;
    result.dirty_levels = rebuild.dirty_levels;

    // incremental_rebuild recomputed fidelity internally before recording the
    // oracle (and set subtree_depth at parent creation), so no separate
    // compute_fidelity_loss / compute_subtree_depths pass runs here
    // (ADR-0023 structural-gap closure). The empty-tree and clean-skip paths
    // leave fidelity fresh: nothing structural changed.

    std::size_t faith_errors = 0;
    result.nodes_re_summarized =
        re_summarize_faithfulness_pass(tree, embedder, llm, opts, cal, faith_errors);
    result.errors = faith_errors;
    result.nodes_processed = result.levels_rebuilt + result.nodes_re_summarized;
    return result;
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
    result = run_two_phase(tree, embedder, llm, hierarchy, cal, opts);
    store.save_tree_with_hierarchy(tree, hierarchy);
    return result;
}

MaintainPassResult run_maintenance_pass(Tree &tree, const setr::core::Embedder &embedder,
                                        const TargetLLM &llm, setr::core::TreeStore &store,
                                        HierarchyState &hierarchy, const Calibration &cal,
                                        const MaintainOptions &opts) {
    MaintainPassResult result;
    if (tree.empty()) {
        save_tree_and_hierarchy(store, tree, hierarchy);
        return result;
    }
    result = run_two_phase(tree, embedder, llm, hierarchy, cal, opts);
    // Try atomic hierarchy save if store is SqliteTreeStore
    save_tree_and_hierarchy(store, tree, hierarchy);
    return result;
}

MaintainPassResult run_maintenance_pass(Tree &tree, const setr::core::Embedder &embedder,
                                        const TargetLLM &llm, setr::core::TreeStore &store,
                                        setr::store::OracleIdSpace oracle_space,
                                        const Calibration &cal, const MaintainOptions &opts) {
    HierarchyState hierarchy;
    // Try to load existing hierarchy if store is Sqlite. The load is in the id
    // space the CALLER declares for `tree` — the oracle it returns is compared
    // against this very arena, so a wrong space would misaddress every id.
    if (auto *sqlite = dynamic_cast<setr::store::SqliteTreeStore *>(&store)) {
        hierarchy = sqlite->load_hierarchy_state(tree, oracle_space);
        return run_maintenance_pass(tree, embedder, llm, *sqlite, hierarchy, cal, opts);
    }
    return run_maintenance_pass(tree, embedder, llm, store, hierarchy, cal, opts);
}

MaintainPassResult trigger_maintain(Tree &tree, const setr::core::Embedder &embedder,
                                    const TargetLLM &llm, setr::core::TreeStore &store,
                                    setr::store::OracleIdSpace oracle_space, const Calibration &cal,
                                    const MaintainOptions &opts) {
    return run_maintenance_pass(tree, embedder, llm, store, oracle_space, cal, opts);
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
    const std::size_t d_emb = embedder.dim();
    const SummarizeOptions summarize_opts{.epsilon = opts.epsilon, .k_anchor = opts.k_anchor};
    std::size_t re_summarized = 0;

    // Fail before the first mutation if the arena cannot satisfy the level-end
    // DP (see require_dp_ready): the DP sits after the commits, so a malformed
    // node would otherwise abort the pass with the tree already rewritten and
    // nothing persisted.
    require_dp_ready(tree, tree.root(), d_emb);

    // Bottom-up level-by-level walk in exact DFS (post-order) visit order: one
    // DFS buckets internal nodes per depth; levels are processed deepest-first,
    // so a parent's draft (and gate) only ever reads its children's COMMITTED
    // summaries — the invariant the sequential post-order walk upheld.
    std::vector<std::vector<NodeId>> nodes_by_depth;
    collect_internal_nodes_by_depth(tree, tree.root(), nodes_by_depth, 0);

    // The pool is created once per pass (workers are lazily spawned and reused
    // across levels) and only when parallelism is actually wanted: 0 = auto
    // (kAutoConcurrencyCap), 1 = sequential, >1 = parallel — mirroring
    // build_tree. ThreadPool lazy-spawns min(max_workers, jobs) workers, so the
    // auto cap costs nothing for a small pass; its constructor rejects 0, so the
    // resolved effective value is always >= 1.
    const std::size_t effective_concurrency =
        opts.max_concurrency == 0 ? kAutoConcurrencyCap : opts.max_concurrency;
    std::unique_ptr<ThreadPool> pool;
    if (effective_concurrency > 1) {
        pool = std::make_unique<ThreadPool>(effective_concurrency);
    }

    for (auto level_it = nodes_by_depth.rbegin(); level_it != nodes_by_depth.rend(); ++level_it) {
        const std::vector<NodeId> &level = *level_it;
        if (level.empty()) {
            continue;
        }

        // (1) Candidate gate — read-only, sequential, per-node. Structural
        // completeness always qualifies (the rebuild's Empty nodes are filled
        // here); the legacy faithfulness criterion applies only while
        // MaintainOptions::faithfulness_gate_enabled is set.
        std::vector<NodeId> candidates;
        candidates.reserve(level.size());
        for (const NodeId P : level) {
            if (needs_resummarize(tree.node(P), opts)) {
                candidates.push_back(P);
            }
        }
        if (candidates.empty()) {
            continue;
        }

        // (2) DRAFT phase — concurrent on the pool (or sequential when
        // effective_concurrency <= 1, i.e. max_concurrency == 1). Every job
        // catches its own std::runtime_error and records it at its own index
        // (each index is written by exactly one worker and read only after the
        // batch drains), so ThreadPool's first-exception rethrow can never
        // escape and a failing node is simply skipped at commit. std::logic_error
        // / std::out_of_range still propagate through the batch (fail fast, same
        // as the legacy pass). The tree is const here: no mutation happens while
        // workers read it.
        std::vector<SummarizeDraft> drafts(candidates.size());
        std::vector<char> draft_failed(candidates.size(), 0);
        const auto draft_job = [&](std::size_t i) {
            try {
                drafts[i] = summarize_draft(tree, embedder, llm, summarize_opts, candidates[i]);
            } catch (const std::runtime_error &) {
                draft_failed[i] = 1;
            }
        };
        if (pool != nullptr) {
            pool->run_batch(candidates.size(), draft_job);
        } else {
            for (std::size_t i = 0; i < candidates.size(); ++i) {
                draft_job(i);
            }
        }

        // (3) COMMIT phase — sequential, in DFS order: commits write P.text and
        // P.own_embedding only (SummarizeDpScope::Deferred), and ONE whole-tree
        // DP runs after the level's commit loop. Output-identical to the retired
        // DP-per-commit: nothing in this loop reads a node's fidelity/loss
        // (the drafts were all produced above and committed in order), and
        // fidelity/loss are a pure function of the tree's texts, own_embeddings
        // and structure — so the values this level's single DP leaves behind are
        // exactly those the last of the per-commit DPs left behind, while the
        // per-candidate DP cost (Θ(N·d) each, with two d-vectors allocated per
        // internal node) drops from one per commit to one per level. The DP runs
        // unconditionally, even when every commit in the level threw: the
        // isolation is per node, and an unchanged tree makes it a no-op. Draft
        // failures and commit failures are isolated exactly like the legacy
        // per-node try/catch around summarize_subtree.
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            if (draft_failed[i] != 0) {
                ++errors;
                continue;
            }
            try {
                commit_summarize(tree, candidates[i], std::move(drafts[i]), d_emb,
                                 SummarizeDpScope::Deferred);
                ++re_summarized;
            } catch (const std::runtime_error &) {
                ++errors;
            }
        }
        // The level-end DP cannot throw: require_dp_ready validated every
        // precondition dp_walk checks over the whole reachable arena before the
        // first commit, the commit loop changes no structure and writes only
        // own_embeddings of the ambient d_emb (commit_summarize's
        // require_embed_dim), and fidelity/loss are recomputed from exactly
        // those values. So this call always returns, and the pass cannot abort
        // between a commit and its persistence.
        setr::core::compute_fidelity_loss(tree, d_emb);
    }
    return re_summarized;
}

std::size_t re_summarize_faithfulness_pass(Tree &tree, const setr::core::Embedder &embedder,
                                           const TargetLLM &llm, const MaintainOptions &opts,
                                           const Calibration &cal) {
    std::size_t errors = 0;
    return re_summarize_faithfulness_pass(tree, embedder, llm, opts, cal, errors);
}

}  // namespace setr::maintain
