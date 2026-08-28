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
#include "setr/maintain/clustering.hpp"
#include "setr/maintain/incremental_rebuild.hpp"
#include "setr/maintain/summarize_draft.hpp"
#include "setr/maintain/thread_pool.hpp"
#include "setr/store/sqlite_tree_store.hpp"

namespace setr::maintain {

namespace {

using setr::core::Embedding;
using setr::core::Node;
using setr::core::NodeId;
using setr::core::Tree;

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

    if (leaf_count == 0) {
        // Empty tree: no hierarchy
        if (auto *sqlite = dynamic_cast<setr::store::SqliteTreeStore *>(&store)) {
            HierarchyState hs;
            sqlite->save_tree_with_hierarchy(tree, hs);
        } else {
            store.save_tree(tree);
        }
        return BuildResult{std::move(tree), 0};
    }

    if (leaf_count == 1) {
        const LeafInput &leaf = leaves.front();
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
        tree.set_root(0);
        setr::core::compute_fidelity_loss(tree, d_emb);
        setr::core::compute_subtree_depths(tree);
        if (auto *sqlite = dynamic_cast<setr::store::SqliteTreeStore *>(&store)) {
            HierarchyState hs;
            // Single leaf has one level
            hs.levels.push_back(PerLevelHierarchyState{});
            hs.levels.back().community_assignment = {0};
            hs.levels.back().knn_adjacency =
                std::vector<std::vector<std::pair<std::size_t, float>>>(1);
            hs.levels.back().height = 0;
            sqlite->save_tree_with_hierarchy(tree, hs);
        } else {
            store.save_tree(tree);
        }
        return BuildResult{std::move(tree), 0};
    }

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

    std::vector<NodeId> members;
    members.reserve(leaf_count);
    std::vector<Embedding> member_centroids;
    member_centroids.reserve(leaf_count);
    for (std::size_t i = 0; i < leaf_count; ++i) {
        const NodeId id = static_cast<NodeId>(i);
        members.push_back(id);
        member_centroids.push_back(tree.node(id).own_embedding);
    }

    constexpr std::size_t kAutoConcurrencyCap = 256;
    ThreadPool pool(opts.max_concurrency == 0 ? kAutoConcurrencyCap : opts.max_concurrency);

    ClusterHierarchyResult result =
        cluster_hierarchy(tree, std::move(members), std::move(member_centroids), opts.resolution,
                          opts.k_neighbors, d_emb);
    tree.set_root(result.root);
    const std::vector<std::vector<NodeId>> &levels = result.levels;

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

    setr::core::compute_subtree_depths(tree);

    // Populate HierarchyState from freshly built levels
    if (auto *sqlite = dynamic_cast<setr::store::SqliteTreeStore *>(&store)) {
        // Build per-level graphs via knn_graph on centroids derived from tree
        std::vector<Graph> per_level_graphs;
        per_level_graphs.reserve(levels.size());
        for (auto &lvl_nodes : levels) {
            std::vector<Embedding> cents;
            cents.reserve(lvl_nodes.size());
            for (NodeId nid : lvl_nodes) {
                const Node &nd = tree.node(nid);
                if (nd.fidelity.empty())
                    cents.push_back(nd.own_embedding);
                else {
                    Embedding c;
                    c.values.resize(d_emb);
                    for (std::size_t i = 0; i < d_emb; ++i)
                        c.values[i] = nd.own_embedding.values[i] + nd.fidelity[i];
                    cents.push_back(std::move(c));
                }
            }
            per_level_graphs.push_back(knn_graph(cents, opts.k_neighbors));
        }
        HierarchyState hs = build_hierarchy_state(tree, levels, per_level_graphs, opts.k_neighbors,
                                                  opts.resolution);
        sqlite->save_tree_with_hierarchy(tree, hs);
    } else {
        store.save_tree(tree);
    }
    return BuildResult{std::move(tree), result.root};
}

}  // namespace setr::maintain
