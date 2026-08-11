#include "tree_rag/maintain/build_tree.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tree_rag/core/embedding.hpp"
#include "tree_rag/core/fidelity.hpp"
#include "tree_rag/maintain/clustering.hpp"
#include "tree_rag/maintain/summarize_draft.hpp"
#include "tree_rag/maintain/thread_pool.hpp"

namespace tree_rag::maintain {

namespace {

using tree_rag::core::Embedding;
using tree_rag::core::Node;
using tree_rag::core::NodeId;
using tree_rag::core::Tree;

// True when `text` is empty or made up solely of whitespace chars.
bool is_blank(std::string_view text) {
    for (const char c : text) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    return true;
}

// The Tree arena assigns every node a contiguous index 0..N-1 (add_node assigns
// the next arena index) but exposes no size(), so find the first out-of-range id
// — the id the next appended node will receive. Mirrors the node_count probe used
// by insert_leaf and the store tests. build_tree owns the arena (it starts
// empty), so this stays exact across every add_node.
std::size_t next_free_id(const Tree& tree) {
    std::size_t id = 0;
    try {
        while (true) {
            (void)tree.node(static_cast<NodeId>(id));
            ++id;
        }
    } catch (const std::out_of_range&) {
        return id;
    }
}

// Mean of the given embeddings, UNNORMALIZED (the birth embedding of a parent is
// the mean of its children's own_embeddings). Fail fast on inconsistent or empty
// inputs: a parent whose children disagree in dimension is a corrupt tree.
Embedding mean_of_embeddings(const std::vector<Embedding>& embeddings) {
    if (embeddings.empty()) {
        throw std::logic_error("build_tree: a new parent must have at least one child");
    }
    const std::size_t dim = embeddings.front().values.size();
    for (const Embedding& e : embeddings) {
        if (e.values.size() != dim) {
            throw std::logic_error("build_tree: child own_embedding dimension " +
                                   std::to_string(e.values.size()) +
                                   " disagrees with the first child's dimension " +
                                   std::to_string(dim));
        }
    }
    std::vector<float> acc(dim, 0.0F);
    for (const Embedding& e : embeddings) {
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

// Create ONE internal node over `child_ids` (ascending), birth-embed it with the
// mean of the children's own_embeddings, then summarize it bottom-up. The node is
// made the root of the partial arena BEFORE the summarize so the whole-tree
// fidelity DP inside summarize_subtree reaches it — at build time the node has no
// parent yet, so it can only see itself if it is the root. The caller re-roots at
// convergence.
NodeId create_summarized_parent(Tree& tree, std::vector<NodeId> child_ids,
                                const tree_rag::core::Embedder& embedder, const TargetLLM& llm,
                                const SummarizeOptions& summarize_opts) {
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
    const NodeId parent_id = static_cast<NodeId>(next_free_id(tree));
    tree.add_node(std::move(parent));
    tree.set_root(parent_id);
    (void)summarize_subtree(tree, embedder, llm, summarize_opts, parent_id);
    return parent_id;
}

}  // namespace

BuildResult build_tree(const std::vector<LeafInput>& leaves,
                       const tree_rag::core::Embedder& embedder, const TargetLLM& llm,
                       tree_rag::core::TreeStore& store, const BuildOptions& opts) {
    // Guard clauses, before any embedding, LLM call, or tree mutation.
    const std::size_t d_emb = embedder.dim();
    if (d_emb == 0) {
        throw std::logic_error("build_tree: embedder.dim() must be positive");
    }
    for (const LeafInput& leaf : leaves) {
        if (is_blank(leaf.text)) {
            throw std::invalid_argument("build_tree: every leaf text must be non-blank");
        }
    }
    if (opts.resolution <= 0.0F) {
        throw std::invalid_argument("build_tree: opts.resolution must be > 0");
    }
    if (opts.min_comm_size == 0) {
        throw std::invalid_argument("build_tree: opts.min_comm_size must be >= 1");
    }
    if (opts.k_neighbors == 0) {
        throw std::invalid_argument("build_tree: opts.k_neighbors must be >= 1");
    }
    if (opts.arity_cap == 0) {
        throw std::invalid_argument("build_tree: opts.arity_cap must be >= 1");
    }

    Tree tree;
    const std::size_t leaf_count = leaves.size();

    // 0 leaves: an empty tree (root id 0), persisted like any other build.
    if (leaf_count == 0) {
        store.save_tree(tree);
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
        tree_rag::core::compute_fidelity_loss(tree, d_emb);
        tree_rag::core::compute_subtree_depths(tree);
        store.save_tree(tree);
        return BuildResult{std::move(tree), 0};
    }

    // Multi-leaf: create ALL leaf nodes first (arena ids 0..L-1 in input order),
    // embedding each text exactly once. Leaves carry a zero fidelity so the first
    // summarize's boundary pass finds a computed fidelity of the right dimension.
    for (const LeafInput& leaf : leaves) {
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

    std::vector<NodeId> current;
    current.reserve(leaf_count);
    std::vector<Embedding> embs;
    embs.reserve(leaf_count);
    for (std::size_t i = 0; i < leaf_count; ++i) {
        const NodeId id = static_cast<NodeId>(i);
        current.push_back(id);
        embs.push_back(tree.node(id).own_embedding);
    }

    // One worker pool per build_tree call, reused across ALL levels
    // (ADR-0015 §2). 0 = auto = up to 256 in-flight summarization calls; the
    // pool spawns workers LAZILY per batch, so a serial-only build (1 community
    // per level, or opts.max_concurrency == 1) never spawns a thread. The pool
    // lives for the whole function and joins its workers on scope exit.
    constexpr std::size_t kAutoConcurrencyCap = 256;
    ThreadPool pool(opts.max_concurrency == 0 ? kAutoConcurrencyCap
                                              : opts.max_concurrency);

    // Cluster-summarize loop, hard-capped at 16 levels.
    constexpr std::size_t kMaxLevels = 16;
    NodeId root = 0;
    bool built = false;
    for (std::size_t level = 0; level < kMaxLevels; ++level) {
        const std::size_t node_count = current.size();

        // a. Exact-kNN + Leiden + small-community merge + arity-cap enforcement.
        const Graph graph = knn_graph(embs, opts.k_neighbors);
        std::vector<std::size_t> part = leiden_communities(graph, opts.resolution);
        part = merge_small_communities(part, embs, opts.min_comm_size);
        part = enforce_arity_cap(part, embs, opts.arity_cap, opts.resolution);
        const std::size_t community_count =
            part.empty() ? 0 : *std::max_element(part.begin(), part.end()) + 1;

        // e. Degenerate guard: no progress (the community count did not decrease
        // vs the previous level's node count) OR the level cap is reached while
        // the count is still > 7 — final root over ALL current nodes, arity
        // violation accepted as the documented last resort.
        const bool no_progress = community_count >= node_count;
        const bool cap_reached = community_count > 7 && level + 1 == kMaxLevels;
        if (no_progress || cap_reached) {
            root = create_summarized_parent(tree, std::move(current), embedder, llm,
                                            opts.summarize);
            built = true;
            break;
        }

        // b + c. One internal node per community (ascending id), summarized
        // bottom-up in creation order. When a level has more than one
        // community and concurrency is enabled, the level's summarizations
        // run as ONE batch on the pool (ADR-0015 §2); the serial loop stays
        // the determinism oracle — the batch must leave a byte-identical
        // arena (same ids, texts, embeddings, fidelity/loss, depths).
        std::vector<NodeId> new_nodes;
        new_nodes.reserve(community_count);
        if (community_count > 1 && opts.max_concurrency > 1) {
            // a + b. Pre-create EVERY parent on the build thread, ascending
            // community order: the child lists and birth mean embeddings are
            // computed exactly as the serial path computes them
            // (mean_of_embeddings over the members' own_embeddings), the text
            // is "", and add_node assigns the arena ids in the same order the
            // serial path would (next_free_id probes the same contiguous
            // arena, so the tracked next id stays exact). No set_root yet —
            // the level root is fixed only after the batch joins.
            std::size_t next_id = next_free_id(tree);
            for (std::size_t c = 0; c < community_count; ++c) {
                std::vector<NodeId> child_ids;
                for (std::size_t i = 0; i < node_count; ++i) {
                    if (part[i] == c) {
                        child_ids.push_back(current[i]);
                    }
                }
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
                new_nodes.push_back(static_cast<NodeId>(next_id));
                tree.add_node(std::move(parent));
                ++next_id;
            }

            // c. One job per parent: the read-only draft + a Subtree-scope
            // commit. Jobs are independent: communities partition this
            // level's nodes, so each parent's subtree is disjoint — drafts
            // read only their own subtree, commits write only their own arena
            // slot plus their own subtree, and no add_node happens during the
            // batch. On a job exception the batch DRAINS and rethrows the
            // LOWEST job index's exception — the same type and message the
            // serial path's first failing community would throw (fail-late vs
            // serial fail-fast parity); it propagates out of build_tree, and
            // nothing is persisted because save_tree runs only after the loop.
            pool.run_batch(community_count, [&tree, &embedder, &llm, &opts,
                                             &new_nodes, d_emb](std::size_t c) {
                const NodeId parent_id = new_nodes[c];
                SummarizeDraft draft =
                    summarize_draft(tree, embedder, llm, opts.summarize, parent_id);
                commit_summarize(tree, parent_id, std::move(draft), d_emb,
                                 SummarizeDpScope::Subtree);
            });

            // d. The root state the serial path leaves behind after its last
            // summarize: the last created parent.
            tree.set_root(new_nodes.back());
        } else {
            for (std::size_t c = 0; c < community_count; ++c) {
                std::vector<NodeId> child_ids;
                for (std::size_t i = 0; i < node_count; ++i) {
                    if (part[i] == c) {
                        child_ids.push_back(current[i]);
                    }
                }
                new_nodes.push_back(create_summarized_parent(tree, std::move(child_ids),
                                                             embedder, llm, opts.summarize));
            }
        }

        // d. 1 community -> that node is the root.
        if (community_count == 1) {
            root = new_nodes.front();
            built = true;
            break;
        }
        // d. <= 7 communities -> a new root over all of them.
        if (community_count <= 7) {
            root = create_summarized_parent(tree, std::move(new_nodes), embedder, llm,
                                            opts.summarize);
            built = true;
            break;
        }
        // d. > 7 communities -> descend one level with the post-summarize
        // own_embeddings of the new internal nodes.
        current = std::move(new_nodes);
        embs.clear();
        embs.reserve(current.size());
        for (const NodeId id : current) {
            embs.push_back(tree.node(id).own_embedding);
        }
    }
    // The loop always breaks (convergence, the degenerate guard, or the cap
    // guard); failing to do so is a logic error, not a data condition.
    if (!built) {
        throw std::logic_error("build_tree: internal error — clustering loop exhausted its "
                               "level cap without converging");
    }

    // The final summarize already ran the canonical fidelity DP from the root;
    // only the structural depth pass remains.
    tree_rag::core::compute_subtree_depths(tree);
    store.save_tree(tree);
    return BuildResult{std::move(tree), root};
}

}  // namespace tree_rag::maintain
