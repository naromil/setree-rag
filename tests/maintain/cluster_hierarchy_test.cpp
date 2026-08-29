// cluster_hierarchy tests (ADR-0021 Decision 9) — the shared multi-level
// clustering primitive extracted from build_tree: the hierarchy shape for a
// fixed leaf set matches what build_tree produces (same child-sets of every
// internal node, modulo arena ids), and the primitive does NOT mutate the
// arena's root (the root-clobber regression guard).
//
// Zero-dependency assert harness (mirrors the other maintain tests): CHECK macro
// + main returning failure. A FakeEmbedder (map overrides + deterministic
// FNV-1a-hash-seeded fallback) supplies the leaf coordinates; a scripted
// FakeLLM stands in for the Target LLM (build_tree's deferred summarization).
// The build case drives a NoopTreeStore; cluster_hierarchy needs no store.

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "setr/core/embedder.hpp"
#include "setr/core/embedding.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/core/tree_store.hpp"
#include "setr/maintain/build_tree.hpp"
#include "setr/maintain/cluster_hierarchy.hpp"
#include "setr/maintain/clustering.hpp"
#include "setr/maintain/target_llm.hpp"

namespace core = setr::core;
namespace maintain = setr::maintain;

namespace {

int g_failures = 0;
#define CHECK(cond, msg, tag)                                                                      \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            ++g_failures;                                                                          \
            std::fprintf(stderr, "  FAIL: %s | %s\n", (msg), (tag));                               \
        }                                                                                          \
    } while (0)

// Floating-point equality within an explicit tolerance (binary-exact dyadic
// coordinates used in the hand-computed expectations stay well inside this).
constexpr double kTol = 1e-4;

// -----------------------------------------------------------------------------------
// Test doubles
// -----------------------------------------------------------------------------------

core::Embedding make_emb(std::vector<float> values) {
    core::Embedding e;
    e.values = std::move(values);
    return e;
}

// A dimension-stable embedder for the maintenance path: explicit `overrides` for
// the assertion texts whose coordinates a test controls, otherwise a
// deterministic FNV-1a-hash-seeded vector in [-1, 1) so nothing degenerates to
// all-zeros.
class FakeEmbedder : public core::Embedder {
  public:
    explicit FakeEmbedder(std::size_t dim) : dim_(dim) {}

    std::size_t dim() const override { return dim_; }

    std::vector<float> embed(std::string_view text) const override {
        const std::string key(text);
        const auto it = overrides.find(key);
        if (it != overrides.end()) {
            return it->second;
        }
        std::uint64_t h = 1469598103934665603ULL;
        for (const char c : key) {
            h ^= static_cast<std::uint64_t>(static_cast<unsigned char>(c));
            h *= 1099511628211ULL;
        }
        std::vector<float> v(dim_, 0.0F);
        for (std::size_t i = 0; i < dim_; ++i) {
            h = h * 6364136223846793005ULL + 1442695040888963407ULL;
            const std::uint64_t lane = (h >> 33) % 2000;
            v[i] = static_cast<float>(static_cast<int>(lane) - 1000) / 1000.0F;
        }
        return v;
    }

    // text -> exact embedding.
    std::map<std::string, std::vector<float>> overrides;

  private:
    std::size_t dim_;
};

// A scripted TargetLLM: call i returns script[i]; a call past the end of the
// script falls back to the short in-budget default draft "ok".
class FakeLLM : public maintain::TargetLLM {
  public:
    explicit FakeLLM(std::vector<std::string> script) : script_(std::move(script)) {}

    maintain::ChatResult complete(const maintain::ChatParams &) const override {
        std::lock_guard<std::mutex> lock(requests_mutex_);
        const std::size_t i = call_count_++;
        maintain::ChatResult result;
        result.content = (i < script_.size()) ? script_[i] : std::string("ok");
        return result;
    }

    std::size_t call_count() const { return call_count_.load(); }

  private:
    std::vector<std::string> script_;
    mutable std::atomic<std::size_t> call_count_{0};
    mutable std::mutex requests_mutex_;
};

// A TreeStore that absorbs saves without persisting — the abstract-interface
// test double for build_tree's inside persistence.
class NoopTreeStore : public core::TreeStore {
  public:
    void save_tree(const core::Tree &) override {}
    core::Tree load_tree() const override {
        throw std::runtime_error("NoopTreeStore: load_tree unsupported in this test");
    }
};

// -----------------------------------------------------------------------------------
// Harness helpers
// -----------------------------------------------------------------------------------

// Canonicalize the subtree rooted at `root` into a sorted multiset of child-set
// descriptors. Each internal node's descriptor is the sorted list of its children's
// canonical labels: "L" for a leaf child, "I<k>" for an internal child (k = the
// child's canonical index, assigned in post-order). Two isomorphic hierarchies
// produce identical descriptor multisets regardless of arena ids — the ADR-0021
// acceptance test's "child-sets modulo arena ids" comparison.
std::vector<std::string> canonical_shape(const core::Tree &tree, core::NodeId root) {
    std::vector<std::string> descriptors;
    std::unordered_map<core::NodeId, std::string> canonical;
    std::function<std::string(core::NodeId)> visit = [&](core::NodeId id) -> std::string {
        const core::Node &n = tree.node(id);
        if (n.is_leaf) {
            return "L";
        }
        std::vector<std::string> child_labels;
        for (const core::NodeId child : n.child_ids) {
            child_labels.push_back(visit(child));
        }
        std::sort(child_labels.begin(), child_labels.end());
        std::string desc = "{";
        for (const std::string &label : child_labels) {
            desc += label + ",";
        }
        desc += "}";
        descriptors.push_back(desc);
        return "I" + std::to_string(descriptors.size() - 1);
    };
    visit(root);
    std::sort(descriptors.begin(), descriptors.end());
    return descriptors;
}

// -----------------------------------------------------------------------------------
// G1 — shape parity: cluster_hierarchy over a leaf set produces the same
// partition as build_tree over the same leaves (modulo arena ids).
// -----------------------------------------------------------------------------------

void run_shape_matches_build_tree() {
    // Two orthogonal clusters: 6 leaves at [1,0], 6 at [0,1].
    std::vector<maintain::LeafInput> leaves;
    FakeEmbedder emb(2);
    for (int i = 1; i <= 6; ++i) {
        const std::string t = "a" + std::to_string(i);
        emb.overrides[t] = {1.0F, 0.0F};
        leaves.push_back(maintain::LeafInput{t});
    }
    for (int i = 1; i <= 6; ++i) {
        const std::string t = "b" + std::to_string(i);
        emb.overrides[t] = {0.0F, 1.0F};
        leaves.push_back(maintain::LeafInput{t});
    }
    emb.overrides["dA"] = {1.0F, 0.0F};
    emb.overrides["dB"] = {0.0F, 1.0F};
    emb.overrides["dRoot"] = {0.5F, 0.5F};
    FakeLLM llm({"dA", "dB", "dRoot"});
    maintain::BuildOptions bopts;
    bopts.resolution = 1.0F;
    bopts.k_neighbors = 32;
    bopts.max_concurrency = 1;  // serial, deterministic
    NoopTreeStore store;
    const maintain::BuildResult built = maintain::build_tree(leaves, emb, llm, store, bopts);

    // The oracle: the same leaves through the shared primitive on a fresh arena.
    core::Tree fresh;
    std::vector<core::NodeId> members;
    std::vector<core::Embedding> centroids;
    for (const maintain::LeafInput &leaf : leaves) {
        core::Node leaf_node;
        leaf_node.text = leaf.text;
        leaf_node.is_leaf = true;
        leaf_node.own_embedding = make_emb(emb.overrides[leaf.text]);
        leaf_node.fidelity = {0.0F, 0.0F};
        const core::NodeId id = fresh.add_node(std::move(leaf_node));
        members.push_back(id);
        centroids.push_back(fresh.node(id).own_embedding);
    }
    const maintain::ClusterHierarchyResult ch =
        maintain::cluster_hierarchy(fresh, members, centroids, 1.0F, 32, 2);

    CHECK(canonical_shape(built.tree, built.root) == canonical_shape(fresh, ch.root),
          "cluster_hierarchy over a leaf set must produce the same partition as "
          "build_tree over the same leaves (modulo arena ids)",
          "shape");
}

// -----------------------------------------------------------------------------------
// G2 — root-clobber regression guard: cluster_hierarchy must NOT mutate the
// arena's root (it returns its own root id; the caller re-roots).
// -----------------------------------------------------------------------------------

void run_root_unchanged() {
    // A tree whose root is id 0, with 8 leaves (4 at [1,0], 4 at [0,1]).
    core::Tree tree;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.0F, 0.0F});
    tree.add_node(std::move(root));
    std::vector<core::NodeId> members;
    std::vector<core::Embedding> centroids;
    for (std::size_t i = 0; i < 8; ++i) {
        core::Node leaf;
        leaf.text = "L" + std::to_string(i + 1) + " fact";
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({i < 4 ? 1.0F : 0.0F, i < 4 ? 0.0F : 1.0F});
        leaf.fidelity = {0.0F, 0.0F};
        const core::NodeId id = tree.add_node(std::move(leaf));
        members.push_back(id);
        centroids.push_back(tree.node(id).own_embedding);
    }
    tree.set_root(0);
    const core::NodeId root_before = tree.root();

    const maintain::ClusterHierarchyResult ch =
        maintain::cluster_hierarchy(tree, members, centroids, 1.0F, 32, 2);

    CHECK(tree.root() == root_before,
          "cluster_hierarchy must NOT mutate the arena's root (root-clobber guard)", "root");
    CHECK(ch.root != 0, "the primitive returns its own root id (the caller re-roots)", "root");
}

// -----------------------------------------------------------------------------------
// Endpoint-aware helpers (Phase 7.3, ADR-0022)
// -----------------------------------------------------------------------------------

// Append a leaf node with the given text and embedding (zero fidelity).
core::NodeId add_leaf(core::Tree &tree, std::string text, std::vector<float> emb) {
    core::Node n;
    n.text = std::move(text);
    n.is_leaf = true;
    n.own_embedding = make_emb(std::move(emb));
    n.fidelity.clear();
    return tree.add_node(std::move(n));
}

// Append an internal node with the given text, children, and (optional) fidelity.
core::NodeId add_internal(core::Tree &tree, std::string text, std::vector<core::NodeId> children,
                          std::vector<float> fidelity = {}) {
    core::Node n;
    n.text = std::move(text);
    n.is_leaf = false;
    n.child_ids = std::move(children);
    n.fidelity = std::move(fidelity);
    return tree.add_node(std::move(n));
}

// Find the reproduced copy of `original` in the arena: a non-leaf node with the
// same text as `original` but a different id (the original becomes a dead,
// unreferenced node). Returns 0 when not found.
core::NodeId find_reproduced(const core::Tree &tree, core::NodeId original) {
    const core::Node &orig = tree.node(original);
    for (core::NodeId id = 0; id < tree.size(); ++id) {
        if (id == original) {
            continue;
        }
        const core::Node &n = tree.node(id);
        if (!n.is_leaf && n.text == orig.text) {
            return id;
        }
    }
    return core::NodeId{0};
}

// member_centroids for the endpoint-aware path: only the dimension matters (the
// loop recomputes every leaf's centroid from the tree). Build a same-size vector
// of zero embeddings of the given dimension.
std::vector<core::Embedding> dummy_centroids(std::size_t n, std::size_t dim) {
    return std::vector<core::Embedding>(n, make_emb(std::vector<float>(dim, 0.0F)));
}

// -----------------------------------------------------------------------------------
// G3 — endpoint-aware primitive (ADR-0022): internal members are dissolved to
// their leaves and their subtrees reproduced via Leiden must-link forced groups.
// -----------------------------------------------------------------------------------

// Subtree endpoints stay atomic: each endpoint root's subtree is reproduced
// exactly (same child set, inherited text + fidelity) and reproduced_count counts
// every endpoint-subtree internal node.
void run_endpoint_subtrees_stay_atomic() {
    core::Tree tree;
    const core::NodeId a1 = add_leaf(tree, "a1", {1.0F, 0.0F});
    const core::NodeId a2 = add_leaf(tree, "a2", {1.0F, 0.0F});
    const core::NodeId b1 = add_leaf(tree, "b1", {0.0F, 1.0F});
    const core::NodeId b2 = add_leaf(tree, "b2", {0.0F, 1.0F});
    const core::NodeId A = add_internal(tree, "A summary", {a1, a2}, {0.1F, 0.2F});
    const core::NodeId B = add_internal(tree, "B summary", {b1, b2}, {0.3F, 0.4F});

    const maintain::ClusterHierarchyResult ch =
        maintain::cluster_hierarchy(tree, {A, B}, dummy_centroids(2, 2), 1.0F, 32, 2);

    CHECK(ch.reproduced_count == 2, "two endpoint-subtree internal nodes reproduced", "atomic");

    const core::NodeId A2 = find_reproduced(tree, A);
    const core::NodeId B2 = find_reproduced(tree, B);
    CHECK(A2 != 0 && B2 != 0, "both endpoint roots have a reproduced copy", "atomic");
    CHECK(tree.node(A2).child_ids == tree.node(A).child_ids,
          "reproduced A keeps the original child set", "atomic");
    CHECK(tree.node(A2).text == tree.node(A).text, "reproduced A inherits the summary", "atomic");
    CHECK(tree.node(A2).fidelity == tree.node(A).fidelity, "reproduced A inherits the fidelity",
          "atomic");
    CHECK(tree.node(B2).child_ids == tree.node(B).child_ids,
          "reproduced B keeps the original child set", "atomic");
    CHECK(tree.node(B2).text == tree.node(B).text, "reproduced B inherits the summary", "atomic");
    CHECK(tree.node(B2).fidelity == tree.node(B).fidelity, "reproduced B inherits the fidelity",
          "atomic");
}

// All-leaf degenerate case == old behavior: reproduced_count stays 0 and
// levels[0] is the input member list (the flat loop is unchanged).
void run_all_leaf_degenerate_matches_old() {
    core::Tree tree;
    std::vector<core::NodeId> members;
    std::vector<core::Embedding> centroids;
    for (int i = 0; i < 4; ++i) {
        const core::NodeId id =
            add_leaf(tree, "L" + std::to_string(i), {i < 2 ? 1.0F : 0.0F, i < 2 ? 0.0F : 1.0F});
        members.push_back(id);
        centroids.push_back(tree.node(id).own_embedding);
    }

    const maintain::ClusterHierarchyResult ch =
        maintain::cluster_hierarchy(tree, members, centroids, 1.0F, 32, 2);

    CHECK(ch.reproduced_count == 0, "all-leaf path leaves reproduced_count at 0", "degenerate");
    CHECK(!ch.levels.empty() && ch.levels[0] == members,
          "levels[0] is the input member list on the all-leaf path", "degenerate");
}

// Forced grouping reproduces an unbalanced endpoint subtree exactly: the
// reproduced structure is isomorphic to the original and the endpoint root
// emerges as the root at its natural level.
void run_forced_grouping_reproduces_unbalanced_subtree() {
    core::Tree tree;
    const core::NodeId l1 = add_leaf(tree, "l1", {1.0F, 0.0F});
    const core::NodeId l2 = add_leaf(tree, "l2", {0.0F, 1.0F});
    const core::NodeId l3 = add_leaf(tree, "l3", {0.0F, 1.0F});
    const core::NodeId M = add_internal(tree, "M summary", {l2, l3}, {0.2F, 0.2F});
    const core::NodeId R = add_internal(tree, "R summary", {l1, M}, {0.5F, 0.5F});

    const maintain::ClusterHierarchyResult ch =
        maintain::cluster_hierarchy(tree, {R}, dummy_centroids(1, 2), 1.0F, 32, 2);

    CHECK(ch.reproduced_count == 2, "both M and R reproduced (unbalanced subtree)", "unbalanced");
    CHECK(ch.root != R, "the reproduced root is a new arena node", "unbalanced");
    CHECK(canonical_shape(tree, R) == canonical_shape(tree, ch.root),
          "reproduced subtree is isomorphic to the original", "unbalanced");
}

// Self-weight stickiness: a heavy cohesive endpoint carries its accumulated
// cohesion and resists merging into a nearby light cluster — it stays a separate
// atomic child of the final root instead of being absorbed.
void run_self_weight_stickiness() {
    core::Tree tree;
    std::vector<core::NodeId> h_leaves;
    for (int i = 0; i < 8; ++i) {
        h_leaves.push_back(add_leaf(tree, "h" + std::to_string(i), {1.0F, 0.0F}));
    }
    const core::NodeId H = add_internal(tree, "H summary", h_leaves, {0.0F, 0.0F});
    // A small light cluster of free leaves close enough that, without the heavy
    // endpoint's carried self-weight, it would be absorbed.
    const core::NodeId f1 = add_leaf(tree, "f1", {0.9F, 0.1F});
    const core::NodeId f2 = add_leaf(tree, "f2", {0.9F, 0.1F});
    // A third free node far from both H and F. With cohesion working, H stays
    // separate from F (close but cohesive) and G is far, so at level 1 there are
    // three separate communities {H2}, {F}, {G} -> no_progress -> the root has
    // THREE children. If the cohesion bookkeeping (carried_self_w) were deleted,
    // H2 would merge with F into one community and the root would have only TWO
    // children {P(H2F), G} — so asserting 3 children proves the test is
    // non-vacuous (it fails when the bookkeeping is removed).
    const core::NodeId g = add_leaf(tree, "g", {-1.0F, -1.0F});

    const maintain::ClusterHierarchyResult ch =
        maintain::cluster_hierarchy(tree, {H, f1, f2, g}, dummy_centroids(4, 2), 1.0F, 32, 2);

    CHECK(ch.reproduced_count == 1, "only the heavy endpoint is reproduced", "stickiness");
    const core::NodeId H2 = find_reproduced(tree, H);
    CHECK(H2 != 0, "heavy endpoint has a reproduced copy", "stickiness");
    const core::Node &root = tree.node(ch.root);
    CHECK(std::find(root.child_ids.begin(), root.child_ids.end(), H2) != root.child_ids.end(),
          "heavy endpoint remains a separate atomic child of the root", "stickiness");
    CHECK(root.child_ids.size() == 3,
          "root has exactly three children: the heavy endpoint, the light cluster, "
          "and the far node — H2 did NOT merge with F despite closeness (cohesion "
          "bookkeeping works)",
          "stickiness");
}

// Wrapper edge case: a 1-member forced group (a 1-child wrapper) must NOT trigger
// the degenerate no_progress guard prematurely — the endpoint subtree is still
// fully reproduced.
void run_wrapper_one_child_no_premature_stop() {
    core::Tree tree;
    const core::NodeId l1 = add_leaf(tree, "l1", {1.0F, 0.0F});
    const core::NodeId l2 = add_leaf(tree, "l2", {0.0F, 1.0F});
    const core::NodeId W = add_internal(tree, "W summary", {l1}, {0.1F, 0.1F});  // 1-child wrapper
    const core::NodeId R = add_internal(tree, "R summary", {W, l2}, {0.5F, 0.5F});

    const maintain::ClusterHierarchyResult ch =
        maintain::cluster_hierarchy(tree, {R}, dummy_centroids(1, 2), 1.0F, 32, 2);

    CHECK(ch.reproduced_count == 2, "wrapper and root both reproduced (no premature stop)",
          "wrapper");
    CHECK(ch.root != R, "reproduced root is a new arena node", "wrapper");
    CHECK(canonical_shape(tree, R) == canonical_shape(tree, ch.root),
          "wrapper subtree reproduced exactly", "wrapper");
}

// Multi-level endpoint reproduction with a free node interleaved below the
// endpoint root (regression pin for the community_count==1 break gate): R
// (height 3) -> {X (height 2, chain to P1/P2), W (height 1)}. At level 2, W's
// reproduction is a FREE node sitting next to X's forced reproduction group —
// the exact configuration where a premature `community_count == 1` break (or
// a forced-group merge) would end the loop below max_height and drop R's
// summary + fidelity. The endpoint root must be reproduced at its natural
// level with its inherited text, and the subtree must survive exactly.
void run_multilevel_endpoint_reproduction_with_free_interleave() {
    core::Tree tree;
    const core::NodeId l1 = add_leaf(tree, "l1", {1.0F, 0.0F});
    const core::NodeId l2 = add_leaf(tree, "l2", {0.0F, 1.0F});
    const core::NodeId l3 = add_leaf(tree, "l3", {1.0F, 0.0F});
    const core::NodeId l4 = add_leaf(tree, "l4", {0.0F, 1.0F});
    const core::NodeId w1 = add_leaf(tree, "w1", {0.5F, 0.5F});
    const core::NodeId w2 = add_leaf(tree, "w2", {0.5F, 0.5F});
    const core::NodeId P1 = add_internal(tree, "P1 summary", {l1, l2}, {0.1F, 0.2F});
    const core::NodeId P2 = add_internal(tree, "P2 summary", {l3, l4}, {0.3F, 0.4F});
    const core::NodeId X = add_internal(tree, "X summary", {P1, P2}, {0.5F, 0.6F});
    const core::NodeId W = add_internal(tree, "W summary", {w1, w2}, {0.7F, 0.8F});
    const core::NodeId R = add_internal(tree, "R summary", {X, W}, {0.9F, 0.9F});
    // Heights: l*/w* = 0, P1/P2/W = 1, X = 2, R = 3 -> max_height 3.

    const maintain::ClusterHierarchyResult ch =
        maintain::cluster_hierarchy(tree, {R}, dummy_centroids(1, 2), 1.0F, 32, 2);

    CHECK(ch.reproduced_count == 5, "P1, P2, X, W and R must all be reproduced", "multi-level");
    const core::NodeId R2 = find_reproduced(tree, R);
    CHECK(R2 != 0 && ch.root == R2, "the endpoint root must be reproduced and BE the returned root",
          "multi-level");
    CHECK(canonical_shape(tree, R) == canonical_shape(tree, ch.root),
          "the multi-level subtree must be reproduced exactly", "multi-level");
}

// Extraction correctness through the public API: with mixed leaf + internal
// members, levels[0] is the ascending dissolved leaf set and reproduced_count
// matches the number of endpoint-subtree internal nodes.
void run_extraction_through_public_api() {
    core::Tree tree;
    const core::NodeId a1 = add_leaf(tree, "a1", {1.0F, 0.0F});
    const core::NodeId a2 = add_leaf(tree, "a2", {1.0F, 0.0F});
    const core::NodeId b1 = add_leaf(tree, "b1", {0.0F, 1.0F});
    const core::NodeId b2 = add_leaf(tree, "b2", {0.0F, 1.0F});
    const core::NodeId f = add_leaf(tree, "f", {0.5F, 0.5F});
    const core::NodeId A = add_internal(tree, "A summary", {a1, a2}, {0.1F, 0.1F});
    const core::NodeId B = add_internal(tree, "B summary", {b1, b2}, {0.2F, 0.2F});

    const maintain::ClusterHierarchyResult ch =
        maintain::cluster_hierarchy(tree, {A, B, f}, dummy_centroids(3, 2), 1.0F, 32, 2);

    const std::vector<core::NodeId> expected_leaves = {a1, a2, b1, b2, f};
    CHECK(!ch.levels.empty() && ch.levels[0] == expected_leaves,
          "levels[0] is the ascending dissolved leaf set", "extraction");
    CHECK(ch.reproduced_count == 2, "both endpoint subtrees reproduced", "extraction");
}

// Guard gap closure: a LEAF member that is a descendant of an internal member
// must throw std::logic_error (pairwise non-ancestor contract), even when the
// leaf has a LOWER arena id than its ancestor internal member (the ordering that
// previously slipped through the guard).
void run_leaf_descendant_of_internal_throws() {
    core::Tree tree;
    const core::NodeId l1 = add_leaf(tree, "l1", {1.0F, 0.0F});
    const core::NodeId A = add_internal(tree, "A summary", {l1}, {0.1F, 0.1F});
    bool threw = false;
    try {
        maintain::cluster_hierarchy(tree, {l1, A}, dummy_centroids(2, 2), 1.0F, 32, 2);
    } catch (const std::logic_error &) {
        threw = true;
    }
    CHECK(threw, "leaf member that is a descendant of an internal member must throw", "leaf-desc");
}

// G4 — seed equivalence (ADR-0023 Decision 4): cluster_hierarchy seeded with
// seed_graphs = {knn_graph(centroids, k)} must produce a bit-identical result
// (root, levels, per-level graphs, per-level partitions) to the unseeded call
// over the same all-leaf arena.
// -----------------------------------------------------------------------------------

bool graph_equal(const maintain::Graph &a, const maintain::Graph &b) {
    if (a.adj.size() != b.adj.size()) return false;
    for (std::size_t i = 0; i < a.adj.size(); ++i) {
        if (a.adj[i].size() != b.adj[i].size()) return false;
        for (std::size_t j = 0; j < a.adj[i].size(); ++j) {
            if (a.adj[i][j].to != b.adj[i][j].to) return false;
            if (std::bit_cast<std::uint32_t>(a.adj[i][j].weight) !=
                std::bit_cast<std::uint32_t>(b.adj[i][j].weight))
                return false;
        }
    }
    return true;
}

// Build a fresh all-leaf arena: 8 leaves, 4 at [1,0] and 4 at [0,1], ids 0..7.
struct LeafArena {
    core::Tree tree;
    std::vector<core::NodeId> members;
    std::vector<core::Embedding> centroids;
};

LeafArena make_leaf_arena() {
    LeafArena a;
    for (std::size_t i = 0; i < 8; ++i) {
        core::Node leaf;
        leaf.text = "S" + std::to_string(i);
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({i < 4 ? 1.0F : 0.0F, i < 4 ? 0.0F : 1.0F});
        leaf.fidelity = {0.0F, 0.0F};
        const core::NodeId id = a.tree.add_node(std::move(leaf));
        a.members.push_back(id);
        a.centroids.push_back(a.tree.node(id).own_embedding);
    }
    return a;
}

void run_seed_equivalence() {
    LeafArena unseeded_arena = make_leaf_arena();
    const maintain::ClusterHierarchyResult unseeded = maintain::cluster_hierarchy(
        unseeded_arena.tree, unseeded_arena.members, unseeded_arena.centroids, 1.0F, 32, 2);
    LeafArena seeded_arena = make_leaf_arena();
    const maintain::Graph seed = maintain::knn_graph(seeded_arena.centroids, 32);
    const maintain::ClusterHierarchyResult seeded = maintain::cluster_hierarchy(
        seeded_arena.tree, seeded_arena.members, seeded_arena.centroids, 1.0F, 32, 2, {seed});

    CHECK(seeded.root == unseeded.root, "seeded root identical to unseeded", "seed-root");
    CHECK(seeded.levels == unseeded.levels, "seeded levels identical to unseeded", "seed-levels");
    CHECK(seeded.reproduced_count == unseeded.reproduced_count,
          "seeded reproduced_count identical to unseeded", "seed-repro");
    CHECK(seeded.per_level_graphs.size() == unseeded.per_level_graphs.size(),
          "seeded per-level graph count identical", "seed-graph-count");
    CHECK(seeded.per_level_partitions == unseeded.per_level_partitions,
          "seeded per-level partitions identical to unseeded", "seed-parts");
    for (std::size_t i = 0; i < unseeded.per_level_graphs.size(); ++i) {
        CHECK(graph_equal(seeded.per_level_graphs[i], unseeded.per_level_graphs[i]),
              "seeded per-level graphs bit-identical to unseeded", "seed-graphs");
    }
}

// Determinism: identical inputs produce identical results (root, levels,
// reproduced_count).
void run_determinism() {
    const auto build = []() {
        core::Tree tree;
        const core::NodeId a1 = add_leaf(tree, "a1", {1.0F, 0.0F});
        const core::NodeId a2 = add_leaf(tree, "a2", {1.0F, 0.0F});
        const core::NodeId b1 = add_leaf(tree, "b1", {0.0F, 1.0F});
        const core::NodeId b2 = add_leaf(tree, "b2", {0.0F, 1.0F});
        const core::NodeId A = add_internal(tree, "A summary", {a1, a2}, {0.1F, 0.1F});
        const core::NodeId B = add_internal(tree, "B summary", {b1, b2}, {0.2F, 0.2F});
        return maintain::cluster_hierarchy(tree, {A, B}, dummy_centroids(2, 2), 1.0F, 32, 2);
    };
    const maintain::ClusterHierarchyResult first = build();
    const maintain::ClusterHierarchyResult second = build();

    CHECK(first.root == second.root, "deterministic root id", "determinism");
    CHECK(first.levels == second.levels, "deterministic levels", "determinism");
    CHECK(first.reproduced_count == second.reproduced_count, "deterministic reproduced_count",
          "determinism");
}

}  // namespace

int main() {
    run_shape_matches_build_tree();
    run_root_unchanged();
    run_endpoint_subtrees_stay_atomic();
    run_all_leaf_degenerate_matches_old();
    run_forced_grouping_reproduces_unbalanced_subtree();
    run_self_weight_stickiness();
    run_wrapper_one_child_no_premature_stop();
    run_multilevel_endpoint_reproduction_with_free_interleave();
    run_extraction_through_public_api();
    run_leaf_descendant_of_internal_throws();
    run_seed_equivalence();
    run_determinism();

    if (g_failures == 0) {
        std::printf("setr-maintain-cluster-hierarchy-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-maintain-cluster-hierarchy-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}