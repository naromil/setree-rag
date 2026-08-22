#include "setr/maintain/build_tree.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "setr/core/embedding.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/maintain/clustering.hpp"
#include "setr/maintain/maintenance_pass.hpp"
#include "setr/maintain/summarize_draft.hpp"
#include "setr/maintain/thread_pool.hpp"

namespace setr::maintain {

namespace {

using setr::core::Embedding;
using setr::core::Node;
using setr::core::NodeId;
using setr::core::Tree;

// True when `text` is empty or made up solely of whitespace chars.
bool is_blank(std::string_view text) {
    for (const char c : text) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    return true;
}

// Mean of the given embeddings, UNNORMALIZED (the birth embedding of a parent is
// the mean of its children's own_embeddings). Fail fast on inconsistent or empty
// inputs: a parent whose children disagree in dimension is a corrupt tree.
Embedding mean_of_embeddings(const std::vector<Embedding> &embeddings) {
    if (embeddings.empty()) {
        throw std::logic_error("build_tree: a new parent must have at least one child");
    }
    const std::size_t dim = embeddings.front().values.size();
    for (const Embedding &e : embeddings) {
        if (e.values.size() != dim) {
            throw std::logic_error(
                "build_tree: child own_embedding dimension " + std::to_string(e.values.size()) +
                " disagrees with the first child's dimension " + std::to_string(dim));
        }
    }
    std::vector<float> acc(dim, 0.0F);
    for (const Embedding &e : embeddings) {
        for (std::size_t k = 0; k < dim; ++k) {
            acc[k] += e.values[k];
        }
    }
    const float count = static_cast<float>(embeddings.size());
    for (std::size_t k = 0; k < dim; ++k) {
        acc[k] /= count;
    }
    return Embedding{std::move(acc)};
}

// The outcome of creating one internal node: its arena id plus its LLM-free
// centroid (the mean of its children's centroids), which seeds the next level's
// clustering. The centroid is deliberately NOT stored on the node — it is
// derived (emb + fid, ADR-0003) — so it is returned to the caller instead.
struct ParentResult {
    NodeId id;
    Embedding centroid;
};

// Create ONE internal node over `child_ids` (ascending): birth-embed it with the
// mean of the children's own_embeddings and compute its centroid as the mean of
// the children's centroids. NO summarization happens here — it is deferred to a
// single global pass after the hierarchy is built. The node is made the root of
// the partial arena so the arena always has a root during the build; the caller
// re-roots at convergence.
ParentResult create_parent(Tree &tree, std::vector<NodeId> child_ids,
                           const std::vector<Embedding> &child_centroids) {
    std::vector<Embedding> child_embs;
    child_embs.reserve(child_ids.size());
    for (const NodeId child_id : child_ids) {
        child_embs.push_back(tree.node(child_id).own_embedding);
    }
    Node parent;
    parent.text = "";
    parent.is_leaf = false;
    parent.own_embedding = mean_of_embeddings(child_embs);
    parent.child_ids = std::move(child_ids);
    const NodeId parent_id = tree.add_node(std::move(parent));
    tree.set_root(parent_id);
    return ParentResult{parent_id, mean_of_embeddings(child_centroids)};
}

// Create a 1-child internal wrapper over a carried-forward singleton LEAF so a
// branch-parent's children stay homogeneous (Layer Invariant, ADR-0018 §1).
// The wrapper carries the leaf's text and embedding (coverage preserved; the
// duplicate-text window is permanent by design, ADR-0020) and a zero fidelity
// (summarize_draft reads every child's fidelity before the parent's commit
// computes it). NO summarization ever runs on a wrapper — it is never added to
// `levels`. The wrapper's centroid equals the leaf's centroid, so clustering
// is unaffected.
NodeId create_wrapper(Tree &tree, NodeId leaf_id, std::size_t d_emb) {
    const Node &leaf = tree.node(leaf_id);
    Node wrapper;
    wrapper.text = leaf.text;
    wrapper.is_leaf = false;
    wrapper.own_embedding = leaf.own_embedding;
    wrapper.fidelity = std::vector<float>(d_emb, 0.0F);
    wrapper.child_ids = {leaf_id};
    return tree.add_node(std::move(wrapper));
}

// True when `ids` mixes leaf and internal nodes (a branch-parent's children
// must be homogeneous — Layer Invariant, ADR-0018 §1).
bool mixes_leaves_and_internals(const Tree &tree, const std::vector<NodeId> &ids) {
    bool has_leaf = false;
    bool has_internal = false;
    for (const NodeId id : ids) {
        if (tree.node(id).is_leaf) {
            has_leaf = true;
        } else {
            has_internal = true;
        }
    }
    return has_leaf && has_internal;
}

// Wrap every leaf member of `ids` via create_wrapper, then return the members
// in `ids` order with each leaf replaced by its wrapper in place — the child
// list of a parent over a mixed set, homogeneous by construction (all internal;
// leaves never appear — Layer Invariant, ADR-0018 §1). Wrappers are created in
// `ids` order, so their arena ids ascend. `ids` is `current` order (new parents
// ascending, then carried singletons ascending), not globally ascending.
std::pair<std::vector<NodeId>, std::vector<Embedding>>
wrap_leaf_members(Tree &tree, const std::vector<NodeId> &ids,
                  const std::vector<Embedding> &member_centroids, std::size_t d_emb) {
    if (ids.size() != member_centroids.size()) {
        throw std::logic_error("build_tree: wrap_leaf_members ids/centroids size mismatch");
    }
    std::vector<NodeId> wrapped;
    std::vector<Embedding> wrapped_centroids;
    wrapped.reserve(ids.size());
    wrapped_centroids.reserve(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (tree.node(ids[i]).is_leaf) {
            wrapped.push_back(create_wrapper(tree, ids[i], d_emb));
        } else {
            wrapped.push_back(ids[i]);
        }
        wrapped_centroids.push_back(member_centroids[i]);
    }
    return {std::move(wrapped), std::move(wrapped_centroids)};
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
    constexpr std::size_t kMaxLevels = 16;
    std::vector<NodeId> current;
    current.reserve(leaf_count);
    std::vector<Embedding> centroids;
    centroids.reserve(leaf_count);
    for (std::size_t i = 0; i < leaf_count; ++i) {
        const NodeId id = static_cast<NodeId>(i);
        current.push_back(id);
        centroids.push_back(tree.node(id).own_embedding);
    }
    std::vector<std::vector<NodeId>> levels;
    levels.reserve(kMaxLevels + 1);
    levels.push_back(current);

    // One worker pool per build_tree call, reused across ALL levels of the
    // deferred summarization pass (ADR-0015 §2). 0 = auto = up to 256 in-flight
    // summarization calls; the pool spawns workers LAZILY per batch, so a
    // serial-only build (1 node per level, or opts.max_concurrency == 1) never
    // spawns a thread. The pool lives for the whole function and joins its
    // workers on scope exit.
    constexpr std::size_t kAutoConcurrencyCap = 256;
    ThreadPool pool(opts.max_concurrency == 0 ? kAutoConcurrencyCap : opts.max_concurrency);

    // Cluster loop, hard-capped at 16 levels. Clustering runs over the LLM-free
    // centroids; NO summarization happens here — every internal node is created
    // with a placeholder text and birth embedding, and all summarization is
    // deferred to a single global pass after the hierarchy is built.
    NodeId root = 0;
    bool built = false;
    for (std::size_t level = 0; level < kMaxLevels; ++level) {
        const std::size_t node_count = current.size();

        // a. Exact-kNN + Leiden + natural sub-clustering over the level's
        // centroids.
        const Graph graph = knn_graph(centroids, opts.k_neighbors);
        std::vector<std::size_t> part = leiden_communities(graph, opts.resolution);
        part = natural_subcluster(part, centroids, opts.resolution);
        const std::size_t community_count =
            part.empty() ? 0 : *std::max_element(part.begin(), part.end()) + 1;

        // e. Degenerate guard: no progress (the community count did not decrease
        // vs the previous level's node count) OR the level cap is reached — a
        // final root over ALL current nodes (no summarize; the deferred pass
        // handles it), then stop. If the current nodes mix leaves and internals
        // (e.g. two clusters plus one isolated leaf), the leaf members are
        // wrapped first so the root's children stay homogeneous (Layer
        // Invariant, ADR-0018 §1).
        const bool no_progress = community_count >= node_count;
        const bool cap_reached = level + 1 == kMaxLevels;
        if (no_progress || cap_reached) {
            std::vector<NodeId> root_children = current;
            std::vector<Embedding> root_child_centroids = centroids;
            if (mixes_leaves_and_internals(tree, root_children)) {
                auto [wrapped, wrapped_centroids] =
                    wrap_leaf_members(tree, root_children, root_child_centroids, d_emb);
                root_children = std::move(wrapped);
                root_child_centroids = std::move(wrapped_centroids);
            }
            ParentResult parent =
                create_parent(tree, std::move(root_children), root_child_centroids);
            root = parent.id;
            levels.push_back({parent.id});
            built = true;
            break;
        }

        // b. One internal node per community of size >= 2 (ascending id): the
        // child lists and birth mean embeddings are computed exactly as before,
        // but no summarization runs here — the node's centroid (mean of its
        // children's centroids) is returned to seed the next level's clustering.
        // c. Singleton communities create NO parent: the member is carried
        // forward to the next level's Leiden.
        std::vector<NodeId> new_nodes;
        std::vector<Embedding> new_centroids;
        std::vector<NodeId> carried;
        std::vector<Embedding> carried_centroids;
        new_nodes.reserve(community_count);
        new_centroids.reserve(community_count);
        for (std::size_t c = 0; c < community_count; ++c) {
            std::vector<NodeId> child_ids;
            std::vector<Embedding> child_centroids;
            for (std::size_t i = 0; i < node_count; ++i) {
                if (part[i] == c) {
                    child_ids.push_back(current[i]);
                    child_centroids.push_back(centroids[i]);
                }
            }
            if (child_ids.size() == 1) {
                carried.push_back(child_ids.front());
                carried_centroids.push_back(child_centroids.front());
                continue;
            }
            // Defensive-only: a mixed community is not expected in practice (a
            // carried singleton's Leiden merge gains tend to be <= 0) but is
            // not provably impossible — the wrap preserves the Layer Invariant
            // (ADR-0018 §1) if it ever occurs.
            if (mixes_leaves_and_internals(tree, child_ids)) {
                auto [wrapped, wrapped_centroids] =
                    wrap_leaf_members(tree, child_ids, child_centroids, d_emb);
                child_ids = std::move(wrapped);
                child_centroids = std::move(wrapped_centroids);
            }
            ParentResult parent = create_parent(tree, std::move(child_ids), child_centroids);
            new_nodes.push_back(parent.id);
            new_centroids.push_back(std::move(parent.centroid));
        }
        // new_nodes is never empty here: the degenerate guard above fired on
        // community_count >= node_count, so community_count < node_count implies
        // at least one community has >= 2 members (a parent each).
        levels.push_back(new_nodes);

        // d. 1 community -> that node is the root (community_count counts
        // singletons, so == 1 means no singletons were carried).
        if (community_count == 1) {
            root = new_nodes.front();
            built = true;
            break;
        }
        // d. > 1 communities -> descend one level: the new parents (ascending
        // community id) followed by the carried singletons (ascending vertex
        // order), with their centroids.
        current = std::move(new_nodes);
        centroids = std::move(new_centroids);
        current.insert(current.end(), carried.begin(), carried.end());
        centroids.insert(centroids.end(), carried_centroids.begin(), carried_centroids.end());
    }
    // The loop always breaks (convergence, the degenerate guard, or the cap
    // guard); failing to do so is a logic error, not a data condition.
    if (!built) {
        throw std::logic_error("build_tree: internal error — clustering loop exhausted its "
                               "level cap without converging");
    }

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
    return BuildResult{std::move(tree), root};
}

}  // namespace setr::maintain
