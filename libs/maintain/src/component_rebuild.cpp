#include "setr/maintain/component_rebuild.hpp"

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "setr/core/embedding.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/maintain/cluster_hierarchy.hpp"
#include "setr/maintain/summarize_subtree.hpp"

namespace setr::maintain {

namespace {

using setr::core::Calibration;
using setr::core::Embedding;
using setr::core::Node;
using setr::core::NodeId;
using setr::core::Tree;

[[noreturn]] void malformed(const std::string &message) {
    throw std::logic_error(message);
}

// True when the node breaches the loss leg of the needs_maintenance gate
// (ADR-0021 Decision 5): per_level_loss(node) > lambda_loss · loss_baseline. The
// loss leg is the subtree-deviation signal that drives the rebuild; the fidelity
// leg drives re-summarization instead (Phase 3), never a rebuild.
bool is_lossy(const Node &node, const Calibration &cal, const MaintainOptions &opts) {
    return per_level_loss(node) > opts.lambda_loss * cal.loss_baseline;
}

// The component traversal (ADR-0021 Decisions 5/10): walk `node`'s subtree,
// claiming lossy nodes into the component and collecting the healthy endpoints
// where traversal stops.
//   lossy node            -> joins the component, continue down
//   1-child internal      -> transparent, pass through (no endpoint)
//   leaf / healthy ≥2     -> endpoint, preserved as-is (traversal stops)
// `visited` guards a malformed cyclic arena from infinite recursion.
void traverse_component(const Tree &tree, NodeId node, const Calibration &cal,
                        const MaintainOptions &opts, std::unordered_set<NodeId> &claimed,
                        std::vector<NodeId> &endpoints, std::unordered_set<NodeId> &visited) {
    if (!visited.insert(node).second) {
        return;  // cycle guard — a corrupt arena must not loop forever
    }
    const Node &n = tree.node(node);
    if (is_lossy(n, cal, opts)) {
        claimed.insert(node);
        for (const NodeId child : n.child_ids) {
            traverse_component(tree, child, cal, opts, claimed, endpoints, visited);
        }
        return;
    }
    if (!n.is_leaf && n.child_ids.size() == 1) {
        traverse_component(tree, n.child_ids.front(), cal, opts, claimed, endpoints, visited);
        return;
    }
    endpoints.push_back(node);
}

// Level-order (topmost-first) enumeration of every node reachable from the root,
// with a visited set guarding a malformed cyclic arena from infinite traversal.
std::vector<NodeId> topmost_first_ids(const Tree &tree) {
    std::vector<NodeId> order;
    if (tree.empty()) {
        return order;
    }
    std::vector<NodeId> frontier{tree.root()};
    std::unordered_set<NodeId> visited{tree.root()};
    while (!frontier.empty()) {
        std::vector<NodeId> next;
        for (const NodeId id : frontier) {
            order.push_back(id);
            for (const NodeId child : tree.node(id).child_ids) {
                if (visited.insert(child).second) {
                    next.push_back(child);
                }
            }
        }
        frontier = std::move(next);
    }
    return order;
}

// The parent of `id` in a well-formed tree, found by walking from the root;
// std::nullopt when `id` is the root (or unreachable — a corrupt arena).
std::optional<NodeId> find_parent(const Tree &tree, NodeId id) {
    if (tree.empty() || tree.root() == id) {
        return std::nullopt;
    }
    std::vector<NodeId> stack{tree.root()};
    std::unordered_set<NodeId> visited{tree.root()};
    while (!stack.empty()) {
        const NodeId cur = stack.back();
        stack.pop_back();
        for (const NodeId child : tree.node(cur).child_ids) {
            if (child == id) {
                return cur;
            }
            if (visited.insert(child).second) {
                stack.push_back(child);
            }
        }
    }
    return std::nullopt;
}

// The endpoint centroid = own_embedding + fidelity (ADR-0003 §3; leaves have
// zero fidelity, so a leaf's centroid is its own_embedding). The centroid is
// derived, never stored — the same convention as the build recipe.
Embedding endpoint_centroid(const Node &endpoint, std::size_t d_emb) {
    Embedding centroid;
    centroid.values.resize(d_emb);
    for (std::size_t k = 0; k < d_emb; ++k) {
        centroid.values[k] = endpoint.own_embedding.values[k] + endpoint.fidelity[k];
    }
    return centroid;
}

}  // namespace

std::vector<Component> find_components(const Tree &tree, const Calibration &cal,
                                       const MaintainOptions &opts) {
    if (tree.empty()) {
        return {};
    }
    std::unordered_set<NodeId> claimed;
    std::vector<Component> components;
    // Topmost-first: a lossy node inside an already-claimed component is not
    // re-claimed (ADR-0021 procedure). Level order guarantees every ancestor is
    // processed before its descendants, so a lossy node with a lossy ancestor is
    // always claimed by that ancestor's component first.
    for (const NodeId id : topmost_first_ids(tree)) {
        const Node &node = tree.node(id);
        if (node.is_leaf) {
            continue;  // leaves are never lossy (loss 0)
        }
        if (claimed.contains(id)) {
            continue;  // already part of a topmost component
        }
        if (!is_lossy(node, cal, opts)) {
            continue;  // not lossy — not a component root
        }
        std::vector<NodeId> endpoints;
        std::unordered_set<NodeId> visited;
        const std::size_t claimed_before = claimed.size();
        for (const NodeId child : node.child_ids) {
            traverse_component(tree, child, cal, opts, claimed, endpoints, visited);
        }
        // The component's node count = P itself + the lossy descendants this
        // traversal claimed (topmost-first guarantees none were claimed before).
        const std::size_t node_count = 1 + (claimed.size() - claimed_before);
        components.push_back(Component{id, std::move(endpoints), node_count});
    }
    return components;
}

ComponentRebuildResult rebuild_component(Tree &tree, const setr::core::Embedder &embedder,
                                         const TargetLLM &llm, const MaintainOptions &opts,
                                         NodeId P, const std::vector<NodeId> &endpoints) {
    // Guard clauses, before any mutation or LLM call. P must exist:
    // Tree::node(P) throws std::out_of_range (a std::logic_error subclass) for a
    // nonexistent id — propagated as-is (documented in the header).
    const Node &p = tree.node(P);
    if (p.is_leaf) {
        malformed("component_rebuild: P id=" + std::to_string(P) +
                  " is a leaf; only internal nodes are rebuilt");
    }
    if (p.child_ids.empty()) {
        malformed("component_rebuild: P id=" + std::to_string(P) +
                  " has no children; nothing to rebuild");
    }
    if (endpoints.empty()) {
        malformed("component_rebuild: endpoints must be non-empty");
    }
    const std::size_t d_emb = embedder.dim();
    if (d_emb == 0) {
        throw std::logic_error("component_rebuild: embedder.dim() must be positive");
    }
    for (const NodeId endpoint : endpoints) {
        const Node &e = tree.node(endpoint);
        if (e.own_embedding.values.size() != d_emb) {
            malformed("component_rebuild: endpoint id=" + std::to_string(endpoint) +
                      " own_embedding dimension " + std::to_string(e.own_embedding.values.size()) +
                      " != d_emb=" + std::to_string(d_emb));
        }
        if (e.fidelity.size() != d_emb) {
            malformed("component_rebuild: endpoint id=" + std::to_string(endpoint) +
                      " has no computed fidelity of dimension d_emb=" + std::to_string(d_emb) +
                      " (got " + std::to_string(e.fidelity.size()) + ")");
        }
    }

    // Every endpoint must be a descendant of P (ADR-0021 Decision 10): the cheap
    // O(subtree) guard. find_components is the only producer and always satisfies
    // this; a direct caller passing an endpoint outside P's subtree is a corrupt
    // region — fail fast before any mutation or LLM call.
    {
        std::unordered_set<NodeId> descendants;
        std::vector<NodeId> stack{p.child_ids.begin(), p.child_ids.end()};
        while (!stack.empty()) {
            const NodeId cur = stack.back();
            stack.pop_back();
            if (!descendants.insert(cur).second) {
                continue;  // cycle guard — a corrupt arena must not loop forever
            }
            for (const NodeId child : tree.node(cur).child_ids) {
                stack.push_back(child);
            }
        }
        for (const NodeId endpoint : endpoints) {
            if (!descendants.contains(endpoint)) {
                malformed("component_rebuild: endpoint id=" + std::to_string(endpoint) +
                          " is not a descendant of P id=" + std::to_string(P));
            }
        }
    }

    // Below the min-component-size floor (ADR-0021 Decision 12): skip, no
    // mutation — the component's loss leg stays breached and the next event
    // retries it.
    if (endpoints.size() < opts.min_component_size) {
        return ComponentRebuildResult{.skipped = true};
    }

    // Endpoint centroids = own_embedding + fidelity (ADR-0003; leaves have zero
    // fidelity so centroid = own_embedding).
    std::vector<Embedding> endpoint_centroids;
    endpoint_centroids.reserve(endpoints.size());
    for (const NodeId endpoint : endpoints) {
        endpoint_centroids.push_back(endpoint_centroid(tree.node(endpoint), d_emb));
    }

    // Cluster the endpoints with the shared build primitive (ADR-0021 Decision
    // 9): the same multi-level loop as build_tree over the same vertices and
    // centroids, so the rebuilt region equals a fresh build by construction.
    // k_neighbors is pinned to 32 (the build default; knn_graph clamps k >= n-1
    // to the complete graph on positive-sim pairs).
    ClusterHierarchyResult result =
        cluster_hierarchy(tree, endpoints, std::move(endpoint_centroids), opts.resolution,
                          /*k_neighbors=*/32, d_emb);
    const NodeId new_root = result.root;

    // Splice the new hierarchy root under P (ADR-0021 procedure): P's children
    // become exactly the new root. The arena stays append-only — the old lossy
    // region's nodes remain in the arena, unreferenced.
    tree.node(P).child_ids = {new_root};

    // If the rebuild converged to a single node (the hierarchy is exactly one
    // internal node over the endpoints — levels = [endpoints, [root]]), P is now
    // a redundant single-child internal, a shape the build never produces
    // (ADR-0021 Decision 11). Splice P away: P's parent adopts the converged
    // node via a child_ids rewrite; if P is the tree root, the converged node
    // becomes the new root. The dead P node stays in the arena, unreferenced.
    bool spliced_away = false;
    if (result.levels.size() == 2) {
        if (P == tree.root()) {
            tree.set_root(new_root);
        } else {
            const std::optional<NodeId> parent = find_parent(tree, P);
            if (!parent) {
                malformed("component_rebuild: P id=" + std::to_string(P) +
                          " is not reachable from the root");
            }
            std::vector<NodeId> &parent_children = tree.node(*parent).child_ids;
            for (NodeId &child : parent_children) {
                if (child == P) {
                    child = new_root;
                    break;
                }
            }
        }
        spliced_away = true;
    }

    // Summarize the new internal nodes bottom-up (levels[1..] — levels[0] is the
    // endpoints), then P (its children changed) unless P was spliced away (a dead
    // node is not summarized). WholeTree scope — NOT build's Subtree scope — so
    // every ancestor gets fresh fidelity after each commit (ADR-0021 Decision 7).
    // Per-node std::runtime_error isolation: a failed node is untouched and
    // retried next pass; std::logic_error / std::out_of_range propagate (a
    // corrupted arena fails loudly).
    const SummarizeOptions summarize_opts{
        .epsilon = opts.epsilon, .k_anchor = opts.k_anchor, .alpha = opts.alpha};
    ComponentRebuildResult out;
    out.rebuilt = true;
    for (std::size_t depth = 1; depth < result.levels.size(); ++depth) {
        out.new_nodes += result.levels[depth].size();
        for (const NodeId node : result.levels[depth]) {
            try {
                (void)summarize_subtree(tree, embedder, llm, summarize_opts, node);
            } catch (const std::runtime_error &) {
                ++out.errors;
            }
        }
    }
    if (!spliced_away) {
        try {
            (void)summarize_subtree(tree, embedder, llm, summarize_opts, P);
        } catch (const std::runtime_error &) {
            ++out.errors;
        }
    }
    return out;
}

}  // namespace setr::maintain
