#include "setr/maintain/build_tree.hpp"

#include <cctype>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "setr/core/embedding.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/maintain/cluster_hierarchy.hpp"
#include "setr/maintain/maintenance_pass.hpp"
#include "setr/maintain/summarize_draft.hpp"
#include "setr/maintain/thread_pool.hpp"

namespace setr::maintain {

namespace {

using setr::core::Embedding;
using setr::core::Node;
using setr::core::NodeId;
using setr::core::Tree;

// Canonical blank predicate — keep byte-identical across
// libs/maintain/src/{insert_leaf,build_tree}.cpp, apps/mcp-server/mcp_server_tools.cpp,
// apps/benchmark/corpus.cpp (ADR-0007: no cross-lib helper to avoid coupling).
bool is_blank(std::string_view text) {
    for (const char c : text) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    return true;
}

}  // namespace

BuildResult build_tree(const std::vector<LeafInput> &leaves, const setr::core::Embedder &embedder,
                       const TargetLLM &llm, setr::core::TreeStore &store,
                       const BuildOptions &opts) {
    // Guard clauses, before any embedding, LLM call, or tree mutation.
    const std::size_t d_emb = embedder.dim();
    if (d_emb == 0) {
        throw std::logic_error("build_tree: embedder.dim() must be positive");
    }
    for (const LeafInput &leaf : leaves) {
        if (is_blank(leaf.text)) {
            throw std::invalid_argument("build_tree: every leaf text must be non-blank");
        }
    }
    if (opts.resolution <= 0.0F) {
        throw std::invalid_argument("build_tree: opts.resolution must be > 0");
    }
    if (opts.k_neighbors == 0) {
        throw std::invalid_argument("build_tree: opts.k_neighbors must be >= 1");
    }

    Tree tree;
    const std::size_t leaf_count = leaves.size();

    // 0 leaves: an empty tree (root id 0), persisted like any other build. The
    // baseline refresh skips its write for an empty tree (no median exists).
    if (leaf_count == 0) {
        store.save_tree(tree);
        (void)refresh_baselines(tree, store, core::Calibration{});
        return BuildResult{std::move(tree), 0};
    }

    // 1 leaf: a single leaf root — no LLM call, fidelity/depth computed and
    // persisted.
    if (leaf_count == 1) {
        const std::vector<float> emb = embedder.embed(leaves[0].text);
        if (emb.size() != d_emb) {
            throw std::logic_error("build_tree: embedder returned " + std::to_string(emb.size()) +
                                   " floats but dim()=" + std::to_string(d_emb));
        }
        Node leaf;
        leaf.text = leaves[0].text;
        leaf.is_leaf = true;
        leaf.own_embedding = Embedding{emb};
        leaf.fidelity = std::vector<float>(d_emb, 0.0F);
        tree.add_node(std::move(leaf));
        tree.set_root(0);
        setr::core::compute_fidelity_loss(tree, d_emb);
        setr::core::compute_subtree_depths(tree);
        store.save_tree(tree);
        // A leaf-only tree has no internal nodes: the refresh skips its write.
        (void)refresh_baselines(tree, store, core::Calibration{});
        return BuildResult{std::move(tree), 0};
    }

    // Multi-leaf: create ALL leaf nodes first (arena ids 0..L-1 in input order),
    // embedding each text exactly once. Leaves carry a zero fidelity so the first
    // summarize's boundary pass finds a computed fidelity of the right dimension.
    for (const LeafInput &leaf : leaves) {
        const std::vector<float> emb = embedder.embed(leaf.text);
        if (emb.size() != d_emb) {
            throw std::logic_error("build_tree: embedder returned " + std::to_string(emb.size()) +
                                   " floats but dim()=" + std::to_string(d_emb));
        }
        Node leaf_node;
        leaf_node.text = leaf.text;
        leaf_node.is_leaf = true;
        leaf_node.own_embedding = Embedding{emb};
        leaf_node.fidelity = std::vector<float>(d_emb, 0.0F);
        tree.add_node(std::move(leaf_node));
    }

    // The current level's nodes and their LLM-free centroids (leaves: centroid =
    // own_embedding, since fidelity is 0). `levels` records every level of the
    // hierarchy (levels[0] = leaves) for the deferred summarization pass.
    std::vector<NodeId> members;
    members.reserve(leaf_count);
    std::vector<Embedding> member_centroids;
    member_centroids.reserve(leaf_count);
    for (std::size_t i = 0; i < leaf_count; ++i) {
        const NodeId id = static_cast<NodeId>(i);
        members.push_back(id);
        member_centroids.push_back(tree.node(id).own_embedding);
    }

    // One worker pool per build_tree call, reused across ALL levels of the
    // deferred summarization pass (ADR-0015 §2). 0 = auto = up to 256 in-flight
    // summarization calls; the pool spawns workers LAZILY per batch, so a
    // serial-only build (1 node per level, or opts.max_concurrency == 1) never
    // spawns a thread. The pool lives for the whole function and joins its
    // workers on scope exit.
    constexpr std::size_t kAutoConcurrencyCap = 256;
    ThreadPool pool(opts.max_concurrency == 0 ? kAutoConcurrencyCap : opts.max_concurrency);

    // Deterministic multi-level clustering loop, extracted into the shared
    // cluster_hierarchy primitive (ADR-0021 Decision 9): per level exact-kNN +
    // Leiden + natural sub-clustering over the level's centroids, one internal
    // node per community of size >= 2 (birth own_embedding = mean of the
    // members' own_embeddings, text ""), singleton carry-forward with leaf
    // wrapping (Layer Invariant, ADR-0018 §1), and the degenerate guard. NO
    // summarization happens here — every internal node is created with a
    // placeholder text and birth embedding, and all summarization is deferred
    // to a single global pass after the hierarchy is built. The primitive
    // returns the root id WITHOUT mutating the arena's root; build_tree
    // re-roots at convergence.
    ClusterHierarchyResult result =
        cluster_hierarchy(tree, std::move(members), std::move(member_centroids), opts.resolution,
                          opts.k_neighbors, d_emb);
    tree.set_root(result.root);
    const std::vector<std::vector<NodeId>> &levels = result.levels;

    // Deferred global summarization pass, bottom-up (depth 1 .. root): each
    // level's nodes are summarized via the read-only draft + a Subtree-scope
    // commit. A level's nodes are disjoint subtrees, so they can be batched on
    // the pool; the final root (a single-element level) is always serial, and its
    // Subtree-scope commit IS the canonical whole-tree fidelity DP — so no
    // separate compute_fidelity_loss is needed after the pass.
    for (std::size_t depth = 1; depth < levels.size(); ++depth) {
        const std::vector<NodeId> &level_nodes = levels[depth];
        const std::size_t level_size = level_nodes.size();
        if (level_size > 1 && opts.max_concurrency != 1) {
            pool.run_batch(
                level_size, [&tree, &embedder, &llm, &opts, &level_nodes, d_emb](std::size_t i) {
                    const NodeId P = level_nodes[i];
                    SummarizeDraft draft = summarize_draft(tree, embedder, llm, opts.summarize, P);
                    commit_summarize(tree, P, std::move(draft), d_emb, SummarizeDpScope::Subtree);
                });
        } else {
            for (const NodeId P : level_nodes) {
                SummarizeDraft draft = summarize_draft(tree, embedder, llm, opts.summarize, P);
                commit_summarize(tree, P, std::move(draft), d_emb, SummarizeDpScope::Subtree);
            }
        }
    }

    // The final root's Subtree-scope commit already ran the canonical fidelity DP
    // from the root; only the structural depth pass remains.
    setr::core::compute_subtree_depths(tree);
    store.save_tree(tree);
    // Mutation-driven calibration (ADR-0006 §1/§2a): refresh the baselines over
    // the built tree and persist them. The return value is discarded — the store
    // write is the point; callers reload from the store.
    (void)refresh_baselines(tree, store, core::Calibration{});
    return BuildResult{std::move(tree), result.root};
}

}  // namespace setr::maintain
