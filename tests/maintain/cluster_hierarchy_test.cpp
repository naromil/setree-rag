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
// Arena-building helpers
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

// member_centroids: only the dimension matters (the loop recomputes every
// leaf's centroid from the tree). Build a same-size vector of zero embeddings
// of the given dimension.
std::vector<core::Embedding> dummy_centroids(std::size_t n, std::size_t dim) {
    return std::vector<core::Embedding>(n, make_emb(std::vector<float>(dim, 0.0F)));
}

// -----------------------------------------------------------------------------------
// G3 — input contract: input members must all be leaves.
// -----------------------------------------------------------------------------------

// All-leaf degenerate case: levels[0] is the input member list (the flat loop is
// unchanged).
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

    CHECK(!ch.levels.empty() && ch.levels[0] == members,
          "levels[0] is the input member list on the all-leaf path", "degenerate");
}

// Guard: an internal input member throws std::invalid_argument — the input
// members must all be leaves.
void run_internal_input_member_throws() {
    core::Tree tree;
    const core::NodeId l1 = add_leaf(tree, "l1", {1.0F, 0.0F});
    const core::NodeId l2 = add_leaf(tree, "l2", {0.0F, 1.0F});
    const core::NodeId A = add_internal(tree, "A summary", {l1, l2}, {0.1F, 0.1F});
    bool threw = false;
    try {
        maintain::cluster_hierarchy(tree, {l1, A}, dummy_centroids(2, 2), 1.0F, 32, 2);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    CHECK(threw, "an internal input member must throw std::invalid_argument", "internal-throws");
}

// G4 — subtree_depth at creation (ADR-0023 structural-gap closure): every node
// created by cluster_hierarchy carries its correct subtree_depth WITHOUT any
// whole-tree compute_subtree_depths pass — leaves 0, wrappers 1, parents
// 1 + max(child depth). Also verifies the extended oracle records align (one
// member/parent/leiden/centroid entry per recorded level).
// -----------------------------------------------------------------------------------
void run_depths_set_at_creation() {
    core::Tree tree;
    std::vector<core::NodeId> members;
    std::vector<core::Embedding> centroids;
    // 2 orthogonal clusters of 4 leaves plus one isolated leaf: level-1 parents,
    // then a degenerate root (the isolated leaf is wrapped).
    for (int i = 0; i < 4; ++i) {
        const core::NodeId id = add_leaf(tree, "A" + std::to_string(i), {1.0F, 0.0F});
        members.push_back(id);
        centroids.push_back(tree.node(id).own_embedding);
    }
    for (int i = 0; i < 4; ++i) {
        const core::NodeId id = add_leaf(tree, "B" + std::to_string(i), {0.0F, 1.0F});
        members.push_back(id);
        centroids.push_back(tree.node(id).own_embedding);
    }
    const core::NodeId s1 = add_leaf(tree, "s1", {-1.0F, 0.0F});
    members.push_back(s1);
    centroids.push_back(tree.node(s1).own_embedding);

    const maintain::ClusterHierarchyResult ch =
        maintain::cluster_hierarchy(tree, members, centroids, 1.0F, 32, 2);

    // Every node's subtree_depth is correct without any depth pass.
    bool ok = true;
    std::function<std::uint32_t(core::NodeId)> check_depth = [&](core::NodeId id) -> std::uint32_t {
        const core::Node &n = tree.node(id);
        if (n.is_leaf) {
            if (n.subtree_depth != 0) ok = false;
            return 0;
        }
        std::uint32_t max_child = 0;
        for (const core::NodeId cid : n.child_ids) {
            max_child = std::max(max_child, check_depth(cid));
        }
        if (n.subtree_depth != max_child + 1) ok = false;
        return n.subtree_depth;
    };
    check_depth(ch.root);
    CHECK(ok, "subtree_depth correct at creation (no whole-tree pass)", "depth-creation");

    // The extended oracle records align with the recorded levels.
    CHECK(ch.per_level_members.size() == ch.levels.size(), "per_level_members aligns with levels",
          "oracle-align");
    CHECK(ch.per_level_parents.size() == ch.levels.size(), "per_level_parents aligns with levels",
          "oracle-align2");
    CHECK(ch.per_level_leiden.size() == ch.levels.size(), "per_level_leiden aligns with levels",
          "oracle-align3");
    CHECK(ch.per_level_centroids.size() == ch.levels.size(),
          "per_level_centroids aligns with levels", "oracle-align4");
    // The final root-level record is the single root node.
    CHECK(ch.per_level_members.back().size() == 1 && ch.per_level_members.back()[0] == ch.root,
          "final member record is {root}", "oracle-root");
}

// Determinism: identical inputs produce identical results (root, levels).
void run_determinism() {
    const auto build = []() {
        core::Tree tree;
        const core::NodeId a1 = add_leaf(tree, "a1", {1.0F, 0.0F});
        const core::NodeId a2 = add_leaf(tree, "a2", {1.0F, 0.0F});
        const core::NodeId b1 = add_leaf(tree, "b1", {0.0F, 1.0F});
        const core::NodeId b2 = add_leaf(tree, "b2", {0.0F, 1.0F});
        std::vector<core::NodeId> members = {a1, a2, b1, b2};
        std::vector<core::Embedding> centroids;
        for (const core::NodeId id : members) {
            centroids.push_back(tree.node(id).own_embedding);
        }
        return maintain::cluster_hierarchy(tree, members, centroids, 1.0F, 32, 2);
    };
    const maintain::ClusterHierarchyResult first = build();
    const maintain::ClusterHierarchyResult second = build();

    CHECK(first.root == second.root, "deterministic root id", "determinism");
    CHECK(first.levels == second.levels, "deterministic levels", "determinism");
}

}  // namespace

int main() {
    run_shape_matches_build_tree();
    run_root_unchanged();
    run_all_leaf_degenerate_matches_old();
    run_internal_input_member_throws();
    run_depths_set_at_creation();
    run_determinism();

    if (g_failures == 0) {
        std::printf("setr-maintain-cluster-hierarchy-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-maintain-cluster-hierarchy-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}