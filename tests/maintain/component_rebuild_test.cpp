// component_rebuild tests (ADR-0021 Decisions 5/9/10/11/12) — the structural
// phase's component scan (find_components) and the per-component rebuild
// (rebuild_component): the loss-leg traversal with transparent 1-child
// pass-through and healthy endpoints, the topmost-first claim, the rebuild's
// partition equality with the shared cluster_hierarchy primitive, the
// P-as-rebuilt-root rule (incl. P-as-root), the below-floor skip + retry, the
// preserved tree root after a non-root rebuild, the fresh ancestor fidelity
// from the WholeTree summarization scope, and the fail-fast guards.
//
// Zero-dependency assert harness (mirrors the other maintain tests): CHECK macro
// + main returning failure. A FakeEmbedder (map overrides + deterministic
// FNV-1a-hash-seeded fallback) supplies the endpoint coordinates; a scripted
// FakeLLM with the "!!!THROW!!!" sentinel convention stands in for the Target
// LLM. No store is involved — find_components is pure and rebuild_component
// never persists.

#include <algorithm>
#include <atomic>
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

#include "setr/core/capability.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/embedding.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/maintain/cluster_hierarchy.hpp"
#include "setr/maintain/component_rebuild.hpp"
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
// all-zeros (which would flatten every similarity comparison).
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

    // text -> exact embedding. An override MAY return a wrong-size vector; that is the
    // embedder-contract corruption the fail-fast tests rely on.
    std::map<std::string, std::vector<float>> overrides;

  private:
    std::size_t dim_;
};

// The sentinel script entry: a script item equal to this exact string makes
// complete() throw std::runtime_error — a simulated transport failure mid-rebuild.
constexpr const char *kThrowSentinel = "!!!THROW!!!";

// A scripted TargetLLM: call i returns script[i]; a call past the end of the script
// falls back to the short in-budget default draft "ok" (a test that overshoots the
// intended call count degrades gracefully instead of throwing). A script entry equal
// to kThrowSentinel throws std::runtime_error("simulated transport failure") — the
// per-node error-isolation surface.
class FakeLLM : public maintain::TargetLLM {
  public:
    explicit FakeLLM(std::vector<std::string> script) : script_(std::move(script)) {}

    maintain::ChatResult complete(const maintain::ChatParams &) const override {
        std::lock_guard<std::mutex> lock(requests_mutex_);
        const std::size_t i = call_count_++;
        if (i < script_.size() && script_[i] == kThrowSentinel) {
            throw std::runtime_error("simulated transport failure");
        }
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

// -----------------------------------------------------------------------------------
// Harness helpers
// -----------------------------------------------------------------------------------

bool floats_approx(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])) > kTol) {
            return false;
        }
    }
    return true;
}

// A full-shape snapshot of a flat arena — every node's child set, text, fidelity and
// loss — used by the "tree not mutated" assertions.
struct TreeSnapshot {
    std::vector<std::vector<core::NodeId>> child_ids;
    std::vector<std::string> texts;
    std::vector<std::vector<float>> fidelities;
    std::vector<float> losses;
};

TreeSnapshot snapshot_tree(const core::Tree &t, std::size_t expected_count) {
    TreeSnapshot s;
    s.child_ids.reserve(expected_count);
    s.texts.reserve(expected_count);
    s.fidelities.reserve(expected_count);
    s.losses.reserve(expected_count);
    for (std::size_t i = 0; i < expected_count; ++i) {
        s.child_ids.push_back(t.node(static_cast<core::NodeId>(i)).child_ids);
        s.texts.push_back(t.node(static_cast<core::NodeId>(i)).text);
        s.fidelities.push_back(t.node(static_cast<core::NodeId>(i)).fidelity);
        s.losses.push_back(t.node(static_cast<core::NodeId>(i)).loss);
    }
    return s;
}

bool snapshot_equal(const TreeSnapshot &a, const TreeSnapshot &b) {
    return a.child_ids == b.child_ids && a.texts == b.texts && a.fidelities == b.fidelities &&
           a.losses == b.losses;
}

// Fail-fast assertions: a call that throws the expected exception type returns true;
// any OTHER exception type propagates (a wrong-type throw is a loud test failure).
bool throws_logic_error(const std::function<void()> &fn) {
    try {
        fn();
    } catch (const std::logic_error &) {
        return true;
    }
    return false;
}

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

// -----------------------------------------------------------------------------------
// Test fixtures
// -----------------------------------------------------------------------------------

// The traversal arena (ADR-0021 Decisions 5/10): root(0, healthy) with two lossy
// subtrees and one nested lossy region inside a healthy endpoint's subtree.
//   root(0) -> P(1, lossy) -> A(2, lossy) -> a1(3), a2(4)          [leaves]
//                             B(5, 1-child, healthy) -> b1(6)      [leaf]
//                             C(7, healthy ≥2) -> c1(8), c2(9), Y(14, lossy) -> y1(15), y2(16)
//                             D(10)                                 [leaf]
//             X(11, lossy) -> x1(12), x2(13)                        [leaves]
// Loss values (hand-set, per_level_loss convention): P/A/X/Y breach a
// 2.0 threshold (loss 10 at depth 1-3); B/C/root are healthy (loss 0).
core::Tree make_component_tree() {
    core::Tree t;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.0F, 0.0F});
    root.loss = 0.0F;
    root.fidelity = {0.0F, 0.0F};
    root.subtree_depth = 4;
    t.add_node(std::move(root));

    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    p.loss = 10.0F;
    p.fidelity = {0.0F, 0.0F};
    p.subtree_depth = 3;
    t.add_node(std::move(p));

    core::Node a;
    a.text = "A";
    a.is_leaf = false;
    a.own_embedding = make_emb({0.0F, 0.0F});
    a.loss = 10.0F;
    a.fidelity = {0.0F, 0.0F};
    a.subtree_depth = 1;
    t.add_node(std::move(a));

    core::Node a1;
    a1.text = "a1 fact";
    a1.is_leaf = true;
    a1.own_embedding = make_emb({1.0F, 0.0F});
    a1.fidelity = {0.0F, 0.0F};
    t.add_node(std::move(a1));
    core::Node a2;
    a2.text = "a2 fact";
    a2.is_leaf = true;
    a2.own_embedding = make_emb({0.0F, 1.0F});
    a2.fidelity = {0.0F, 0.0F};
    t.add_node(std::move(a2));

    core::Node b;
    b.text = "B";
    b.is_leaf = false;
    b.own_embedding = make_emb({0.0F, 0.0F});
    b.loss = 0.0F;
    b.fidelity = {0.0F, 0.0F};
    b.subtree_depth = 1;
    t.add_node(std::move(b));

    core::Node b1;
    b1.text = "b1 fact";
    b1.is_leaf = true;
    b1.own_embedding = make_emb({0.5F, 0.5F});
    b1.fidelity = {0.0F, 0.0F};
    t.add_node(std::move(b1));

    core::Node c;
    c.text = "C";
    c.is_leaf = false;
    c.own_embedding = make_emb({0.0F, 0.0F});
    c.loss = 0.0F;
    c.fidelity = {0.0F, 0.0F};
    c.subtree_depth = 2;
    t.add_node(std::move(c));

    core::Node c1;
    c1.text = "c1 fact";
    c1.is_leaf = true;
    c1.own_embedding = make_emb({1.0F, 0.0F});
    c1.fidelity = {0.0F, 0.0F};
    t.add_node(std::move(c1));
    core::Node c2;
    c2.text = "c2 fact";
    c2.is_leaf = true;
    c2.own_embedding = make_emb({0.0F, 1.0F});
    c2.fidelity = {0.0F, 0.0F};
    t.add_node(std::move(c2));

    core::Node d;
    d.text = "D fact";
    d.is_leaf = true;
    d.own_embedding = make_emb({0.25F, 0.75F});
    d.fidelity = {0.0F, 0.0F};
    t.add_node(std::move(d));

    core::Node x;
    x.text = "X";
    x.is_leaf = false;
    x.own_embedding = make_emb({0.0F, 0.0F});
    x.loss = 10.0F;
    x.fidelity = {0.0F, 0.0F};
    x.subtree_depth = 1;
    t.add_node(std::move(x));

    core::Node x1;
    x1.text = "x1 fact";
    x1.is_leaf = true;
    x1.own_embedding = make_emb({1.0F, 0.0F});
    x1.fidelity = {0.0F, 0.0F};
    t.add_node(std::move(x1));
    core::Node x2;
    x2.text = "x2 fact";
    x2.is_leaf = true;
    x2.own_embedding = make_emb({0.0F, 1.0F});
    x2.fidelity = {0.0F, 0.0F};
    t.add_node(std::move(x2));

    core::Node y;
    y.text = "Y";
    y.is_leaf = false;
    y.own_embedding = make_emb({0.0F, 0.0F});
    y.loss = 10.0F;
    y.fidelity = {0.0F, 0.0F};
    y.subtree_depth = 1;
    t.add_node(std::move(y));

    core::Node y1;
    y1.text = "y1 fact";
    y1.is_leaf = true;
    y1.own_embedding = make_emb({1.0F, 0.0F});
    y1.fidelity = {0.0F, 0.0F};
    t.add_node(std::move(y1));
    core::Node y2;
    y2.text = "y2 fact";
    y2.is_leaf = true;
    y2.own_embedding = make_emb({0.0F, 1.0F});
    y2.fidelity = {0.0F, 0.0F};
    t.add_node(std::move(y2));

    t.node(0).child_ids = {1, 11};
    t.node(1).child_ids = {2, 5, 7, 10};
    t.node(2).child_ids = {3, 4};
    t.node(5).child_ids = {6};
    t.node(7).child_ids = {8, 9, 14};
    t.node(14).child_ids = {15, 16};
    t.node(11).child_ids = {12, 13};
    t.set_root(0);
    return t;
}

// The rebuild arena — root(0) -> P(1, lossy) -> 8 leaves (ids 2..9). The leaves
// split 4+4 into two orthogonal clusters ({1,0} x4, {0,1} x4), so the shared
// primitive's hierarchy is multi-node (8 -> 2 -> 1) and P stays the rebuilt root.
core::Tree make_rebuild_tree() {
    core::Tree t;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(root));

    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    p.loss = 10.0F;
    p.subtree_depth = 1;
    t.add_node(std::move(p));

    for (std::size_t i = 0; i < 8; ++i) {
        core::Node leaf;
        leaf.text = "L" + std::to_string(i + 1) + " fact";
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({i < 4 ? 1.0F : 0.0F, i < 4 ? 0.0F : 1.0F});
        leaf.fidelity = {0.0F, 0.0F};
        t.add_node(std::move(leaf));
    }

    t.node(0).child_ids = {1};
    t.node(1).child_ids = {2, 3, 4, 5, 6, 7, 8, 9};
    t.set_root(0);
    return t;
}

// The rebuilt-root arena — root(0) -> P(1, lossy) -> 5 leaves (ids 2..6), all at
// the SAME embedding {0.5, 0.5}: the shared primitive converges to a single node,
// so P is the root of the rebuilt hierarchy (P adopts the primitive root's
// children; the primitive root becomes a dead node).
core::Tree make_rebuilt_root_tree() {
    core::Tree t;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(root));

    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    p.loss = 10.0F;
    p.subtree_depth = 1;
    t.add_node(std::move(p));

    for (std::size_t i = 0; i < 5; ++i) {
        core::Node leaf;
        leaf.text = "L" + std::to_string(i + 1) + " fact";
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({0.5F, 0.5F});
        leaf.fidelity = {0.0F, 0.0F};
        t.add_node(std::move(leaf));
    }

    t.node(0).child_ids = {1};
    t.node(1).child_ids = {2, 3, 4, 5, 6};
    t.set_root(0);
    return t;
}

// The rebuilt-root-as-root arena — P(0, lossy) IS the tree root, with 5 leaves
// (ids 1..5) all at {0.5, 0.5}: P stays the root of the rebuilt hierarchy (the
// primitive root becomes a dead node; the tree root is never rewritten).
core::Tree make_rebuilt_root_as_root_tree() {
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    p.loss = 10.0F;
    p.subtree_depth = 1;
    t.add_node(std::move(p));

    for (std::size_t i = 0; i < 5; ++i) {
        core::Node leaf;
        leaf.text = "L" + std::to_string(i + 1) + " fact";
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({0.5F, 0.5F});
        leaf.fidelity = {0.0F, 0.0F};
        t.add_node(std::move(leaf));
    }

    t.node(0).child_ids = {1, 2, 3, 4, 5};
    t.set_root(0);
    return t;
}

// The below-floor arena — root(0) -> P(1, lossy) -> 3 leaves (ids 2..4): fewer
// than the default min_component_size (5), so the rebuild must skip.
core::Tree make_below_floor_tree() {
    core::Tree t;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(root));

    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    p.loss = 10.0F;
    p.subtree_depth = 1;
    t.add_node(std::move(p));

    for (std::size_t i = 0; i < 3; ++i) {
        core::Node leaf;
        leaf.text = "L" + std::to_string(i + 1) + " fact";
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({0.5F, 0.5F});
        leaf.fidelity = {0.0F, 0.0F};
        t.add_node(std::move(leaf));
    }

    t.node(0).child_ids = {1};
    t.node(1).child_ids = {2, 3, 4};
    t.set_root(0);
    return t;
}

// The endpoint-aware rebuild arena — root(0) -> P(1, lossy) with a healthy
// ≥2-child internal endpoint E(2) plus four leaves (ids 3..6). E is dissolved to
// its two leaves (ids 7,8) and reproduced exactly as E2; the four leaves cluster
// into F; E2 and F are orthogonal, so the rebuilt root (P) adopts two children.
// Endpoints = {2,3,4,5,6} (5 >= min_component_size 5, so the rebuild runs).
core::Tree make_endpoint_rebuild_tree() {
    core::Tree t;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(root));

    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    p.loss = 10.0F;
    p.subtree_depth = 2;
    t.add_node(std::move(p));

    core::Node e;
    e.text = "E summary";
    e.is_leaf = false;
    e.own_embedding = make_emb({0.0F, 0.0F});
    e.fidelity = {0.1F, 0.1F};
    e.loss = 0.0F;  // healthy — an endpoint, not part of the lossy region
    e.subtree_depth = 1;
    t.add_node(std::move(e));

    for (std::size_t i = 0; i < 4; ++i) {
        core::Node leaf;
        leaf.text = "L" + std::to_string(i + 1) + " fact";
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({0.0F, 1.0F});
        leaf.fidelity = {0.0F, 0.0F};
        t.add_node(std::move(leaf));
    }

    core::Node e1;
    e1.text = "e1 fact";
    e1.is_leaf = true;
    e1.own_embedding = make_emb({1.0F, 0.0F});
    e1.fidelity = {0.0F, 0.0F};
    t.add_node(std::move(e1));
    core::Node e2;
    e2.text = "e2 fact";
    e2.is_leaf = true;
    e2.own_embedding = make_emb({1.0F, 0.0F});
    e2.fidelity = {0.0F, 0.0F};
    t.add_node(std::move(e2));

    t.node(0).child_ids = {1};
    t.node(1).child_ids = {2, 3, 4, 5, 6};
    t.node(2).child_ids = {7, 8};
    t.set_root(0);
    return t;
}

// -----------------------------------------------------------------------------------
// G1 — find_components: the loss-leg traversal
// -----------------------------------------------------------------------------------

void run_find_components_traversal() {
    core::Tree tree = make_component_tree();
    const core::Calibration cal;           // loss_baseline 1.0
    const maintain::MaintainOptions opts;  // lambda_loss 2.0 -> threshold 2.0
    const TreeSnapshot before = snapshot_tree(tree, tree.size());

    const std::vector<maintain::Component> components = maintain::find_components(tree, cal, opts);

    // Three topmost lossy regions, in topmost-first order: P (level 1), X (level
    // 1), then Y (level 3, nested inside the healthy endpoint C's subtree).
    CHECK(components.size() == 3, "exactly three topmost lossy regions", "traverse");
    CHECK(components[0].topmost == 1, "the first component is rooted at P", "traverse");
    CHECK(components[0].endpoints == std::vector<core::NodeId>({3, 4, 6, 7, 10}),
          "P's endpoints: A's leaves (lossy join + descend), b1 (1-child "
          "pass-through), C (healthy ≥2 stop), D (leaf)",
          "traverse");
    CHECK(components[1].topmost == 11, "the second component is rooted at X", "traverse");
    CHECK(components[1].endpoints == std::vector<core::NodeId>({12, 13}),
          "X's endpoints are its two leaves", "traverse");
    CHECK(components[2].topmost == 14,
          "the third component is rooted at Y (nested inside C's subtree)", "traverse");
    CHECK(components[2].endpoints == std::vector<core::NodeId>({15, 16}),
          "Y's endpoints are its two leaves", "traverse");

    // The lossy node A (id 2) inside P's component is NOT re-claimed as its own
    // component — the components.size() == 3 check above pins that.
    CHECK(snapshot_equal(before, snapshot_tree(tree, tree.size())),
          "find_components must be read-only: the arena is untouched", "traverse");
}

// -----------------------------------------------------------------------------------
// G2 — rebuild partition == cluster_hierarchy over the same endpoints
// -----------------------------------------------------------------------------------

void run_rebuild_partition_matches_cluster_hierarchy() {
    core::Tree tree = make_rebuild_tree();
    FakeEmbedder emb(2);
    FakeLLM llm({"s1", "s2", "s3", "s4"});
    maintain::MaintainOptions opts;

    const maintain::ComponentRebuildResult res =
        maintain::rebuild_component(tree, emb, llm, opts, 1, {2, 3, 4, 5, 6, 7, 8, 9});

    CHECK(res.rebuilt && !res.skipped, "the rebuild must run", "partition");
    CHECK(res.new_nodes == 3, "the 8-leaf component must materialize 3 internal nodes (8->2->1)",
          "partition");
    CHECK(res.errors == 0, "no summarize failures", "partition");
    CHECK(llm.call_count() == 3,
          "p1 + p2 + P = 3 summarize calls (the dead root is not summarized)", "partition");

    // P itself is the root of the rebuilt hierarchy: P's children are the adopted
    // children (the primitive root's children).
    const core::NodeId rebuilt_root = 1;

    // The oracle: the same endpoints and centroids through the shared primitive on
    // a fresh arena. The rebuild's partition must equal it modulo arena ids.
    core::Tree fresh;
    std::vector<core::NodeId> members;
    std::vector<core::Embedding> centroids;
    for (std::size_t i = 0; i < 8; ++i) {
        core::Node leaf;
        leaf.text = "L" + std::to_string(i + 1) + " fact";
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({i < 4 ? 1.0F : 0.0F, i < 4 ? 0.0F : 1.0F});
        leaf.fidelity = {0.0F, 0.0F};
        const core::NodeId id = fresh.add_node(std::move(leaf));
        members.push_back(id);
        centroids.push_back(fresh.node(id).own_embedding);
    }
    const maintain::ClusterHierarchyResult ch =
        maintain::cluster_hierarchy(fresh, members, centroids, opts.resolution, 32, 2);

    CHECK(canonical_shape(tree, rebuilt_root) == canonical_shape(fresh, ch.root),
          "the rebuild's partition must equal cluster_hierarchy's over the same "
          "endpoints and centroids (modulo arena ids)",
          "partition");
}

// -----------------------------------------------------------------------------------
// G2b — endpoint-aware rebuild (ADR-0022): a component whose endpoints include a
// healthy ≥2-child internal node is rebuilt through the endpoint-aware path.
// -----------------------------------------------------------------------------------

void run_endpoint_aware_rebuild() {
    core::Tree tree = make_endpoint_rebuild_tree();
    FakeEmbedder emb(2);
    FakeLLM llm({"sF", "sP"});
    maintain::MaintainOptions opts;

    const maintain::ComponentRebuildResult res =
        maintain::rebuild_component(tree, emb, llm, opts, 1, {2, 3, 4, 5, 6});

    CHECK(res.rebuilt && !res.skipped, "the endpoint-aware rebuild must run", "endpoint");
    CHECK(res.reproduced_count == 1, "the healthy internal endpoint E is reproduced exactly once",
          "endpoint");
    CHECK(res.errors == 0, "no summarize failures", "endpoint");
    CHECK(llm.call_count() == 2,
          "F + P = 2 summarize calls (E2 keeps its inherited summary, never re-summarized)",
          "endpoint");

    // (a) E is reproduced atomically as E2, a child of the rebuilt root P.
    const core::NodeId E2 = find_reproduced(tree, 2);
    CHECK(E2 != 0, "the internal endpoint E has a reproduced copy E2", "endpoint");
    const core::Node &p = tree.node(1);
    CHECK(std::find(p.child_ids.begin(), p.child_ids.end(), E2) != p.child_ids.end(),
          "E2 is an atomic child of the rebuilt root P (never split)", "endpoint");

    // (b) E's subtree is reproduced exactly: same structure, inherited summary.
    // The fidelity is inherited at reproduction time, then recomputed by the
    // WholeTree summarization scope's DP — so it must equal the canonical
    // whole-tree DP over the post-rebuild arena (fresh, not stale).
    CHECK(canonical_shape(tree, E2) == canonical_shape(tree, 2),
          "E2's subtree is isomorphic to E's original subtree", "endpoint");
    CHECK(tree.node(E2).text == "E summary", "E2 inherits E's summary", "endpoint");
    {
        core::Tree copy = tree;
        core::compute_fidelity_loss(copy, 2);
        CHECK(floats_approx(tree.node(E2).fidelity, copy.node(E2).fidelity),
              "E2's fidelity is fresh (whole-tree DP recomputed it)", "endpoint");
    }

    // (d) P adopts the rebuilt root's children (P-as-root, ADR-0021 Decision 11)
    // and stays the internal rebuilt root. (P's own_embedding is adopted too, but
    // is immediately overwritten by P's own summarization, so only the adopted
    // children are observable.)
    CHECK(p.child_ids.size() == 2, "P adopts the rebuilt root's two children (E2, F)", "endpoint");
    CHECK(!p.is_leaf, "P remains the internal rebuilt root", "endpoint");

    // (e) the tree root is preserved for a non-root P.
    CHECK(tree.root() == 0, "a non-root rebuild preserves the tree root", "endpoint");

    // (c) determinism: identical trees rebuild to identical canonical shape +
    // reproduced_count.
    const auto rebuild = []() {
        core::Tree t = make_endpoint_rebuild_tree();
        FakeEmbedder e2(2);
        FakeLLM l2({"sF", "sP"});
        const maintain::ComponentRebuildResult r =
            maintain::rebuild_component(t, e2, l2, maintain::MaintainOptions{}, 1, {2, 3, 4, 5, 6});
        return std::make_pair(canonical_shape(t, 1), r.reproduced_count);
    };
    const auto first = rebuild();
    const auto second = rebuild();
    CHECK(first.first == second.first, "deterministic rebuilt canonical shape", "endpoint");
    CHECK(first.second == second.second, "deterministic reproduced_count", "endpoint");
}

// -----------------------------------------------------------------------------------
// G3 — P as the rebuilt root (incl. P-as-root)
// -----------------------------------------------------------------------------------

void run_p_as_rebuilt_root() {
    core::Tree tree = make_rebuilt_root_tree();
    FakeEmbedder emb(2);
    FakeLLM llm({"splice"});
    maintain::MaintainOptions opts;

    const maintain::ComponentRebuildResult res =
        maintain::rebuild_component(tree, emb, llm, opts, 1, {2, 3, 4, 5, 6});

    CHECK(res.rebuilt && !res.skipped, "the rebuild must run", "splice");
    CHECK(res.new_nodes == 1, "identical endpoints converge to a single node", "splice");
    CHECK(res.errors == 0, "no summarize failures", "splice");
    CHECK(llm.call_count() == 1, "only P is summarized (the dead root is not)", "splice");

    // P is the root of the rebuilt hierarchy: P keeps its children (the adopted
    // leaves) and remains the root's child; the tree root is preserved.
    CHECK(tree.node(0).child_ids == std::vector<core::NodeId>({1}), "P remains the root's child",
          "splice");
    CHECK(tree.node(1).child_ids == std::vector<core::NodeId>({2, 3, 4, 5, 6}),
          "P keeps its children (the adopted leaves)", "splice");
    CHECK(!tree.node(1).is_leaf, "P remains internal", "splice");
    CHECK(tree.root() == 0, "a non-root rebuild must preserve the tree root", "splice");

    // The dead node is the primitive's new_root (a new id, not P), unreferenced.
    std::vector<core::NodeId> dead;
    for (std::size_t i = 0; i < tree.size(); ++i) {
        bool referenced = false;
        for (std::size_t j = 0; j < tree.size(); ++j) {
            const std::vector<core::NodeId> &children =
                tree.node(static_cast<core::NodeId>(j)).child_ids;
            if (std::find(children.begin(), children.end(), static_cast<core::NodeId>(i)) !=
                children.end()) {
                referenced = true;
            }
        }
        if (!referenced && static_cast<core::NodeId>(i) != tree.root()) {
            dead.push_back(static_cast<core::NodeId>(i));
        }
    }
    CHECK(dead.size() == 1 && dead[0] != 1,
          "exactly one dead node (the primitive's new_root), not P", "splice");
}

void run_p_as_root_rebuild() {
    core::Tree tree = make_rebuilt_root_as_root_tree();
    FakeEmbedder emb(2);
    FakeLLM llm({"splice"});
    maintain::MaintainOptions opts;

    const maintain::ComponentRebuildResult res =
        maintain::rebuild_component(tree, emb, llm, opts, 0, {1, 2, 3, 4, 5});

    CHECK(res.rebuilt && !res.skipped, "the rebuild must run", "splice-root");
    CHECK(res.new_nodes == 1, "identical endpoints converge to a single node", "splice-root");
    CHECK(res.errors == 0, "no summarize failures", "splice-root");

    // P stays the root (id 0) and keeps its children; the dead node is the
    // primitive's new_root (a new id, not P).
    CHECK(tree.root() == 0, "P remains the tree root", "splice-root");
    CHECK(tree.node(0).child_ids == std::vector<core::NodeId>({1, 2, 3, 4, 5}),
          "P keeps its children (the adopted leaves)", "splice-root");
    CHECK(!tree.node(0).is_leaf, "P remains internal", "splice-root");

    // The dead node is the primitive's new_root (a new id, not P), unreferenced.
    std::vector<core::NodeId> dead;
    for (std::size_t i = 0; i < tree.size(); ++i) {
        bool referenced = false;
        for (std::size_t j = 0; j < tree.size(); ++j) {
            const std::vector<core::NodeId> &children =
                tree.node(static_cast<core::NodeId>(j)).child_ids;
            if (std::find(children.begin(), children.end(), static_cast<core::NodeId>(i)) !=
                children.end()) {
                referenced = true;
            }
        }
        if (!referenced && static_cast<core::NodeId>(i) != tree.root()) {
            dead.push_back(static_cast<core::NodeId>(i));
        }
    }
    CHECK(dead.size() == 1 && dead[0] != 0,
          "exactly one dead node (the primitive's new_root), not P", "splice-root");
}

// -----------------------------------------------------------------------------------
// G4 — below-floor skip + retry
// -----------------------------------------------------------------------------------

void run_below_floor_skip_and_retry() {
    core::Tree tree = make_below_floor_tree();
    FakeEmbedder emb(2);
    FakeLLM llm({});
    maintain::MaintainOptions opts;  // min_component_size defaults to 5
    const TreeSnapshot before = snapshot_tree(tree, tree.size());

    const maintain::ComponentRebuildResult res =
        maintain::rebuild_component(tree, emb, llm, opts, 1, {2, 3, 4});

    CHECK(res.skipped && !res.rebuilt, "3 endpoints < 5 must skip the rebuild", "floor");
    CHECK(res.new_nodes == 0 && res.errors == 0, "a skip materializes nothing", "floor");
    CHECK(llm.call_count() == 0, "a skip must never call the LLM", "floor");
    CHECK(snapshot_equal(before, snapshot_tree(tree, tree.size())),
          "a skip must leave the tree untouched", "floor");

    // Retry: the loss leg stays breached, so the next scan still finds the
    // component with the same endpoints.
    const core::Calibration cal;
    const std::vector<maintain::Component> components = maintain::find_components(tree, cal, opts);
    CHECK(components.size() == 1 && components[0].topmost == 1 &&
              components[0].endpoints == std::vector<core::NodeId>({2, 3, 4}),
          "the skipped component must be found again on the next event", "floor");
}

// -----------------------------------------------------------------------------------
// G5 — tree root preserved after a non-root rebuild
// -----------------------------------------------------------------------------------

void run_root_preserved_after_non_root_rebuild() {
    core::Tree tree = make_rebuild_tree();
    FakeEmbedder emb(2);
    FakeLLM llm({"s1", "s2", "s3", "s4"});
    maintain::MaintainOptions opts;
    const core::NodeId root_before = tree.root();

    const maintain::ComponentRebuildResult res =
        maintain::rebuild_component(tree, emb, llm, opts, 1, {2, 3, 4, 5, 6, 7, 8, 9});

    CHECK(res.rebuilt, "the rebuild must run", "root");
    CHECK(tree.root() == root_before, "a non-root rebuild must preserve the tree root", "root");
}

// -----------------------------------------------------------------------------------
// G6 — ancestor fidelity fresh after a rebuild (WholeTree scope)
// -----------------------------------------------------------------------------------

void run_ancestor_fidelity_fresh() {
    core::Tree tree = make_rebuild_tree();
    tree.node(0).fidelity = {99.0F, 99.0F};  // stale the ancestor before the rebuild
    FakeEmbedder emb(2);
    FakeLLM llm({"s1", "s2", "s3", "s4"});
    maintain::MaintainOptions opts;

    const maintain::ComponentRebuildResult res =
        maintain::rebuild_component(tree, emb, llm, opts, 1, {2, 3, 4, 5, 6, 7, 8, 9});

    CHECK(res.rebuilt && res.errors == 0, "the rebuild must complete cleanly", "fid");
    CHECK(!floats_approx(tree.node(0).fidelity, {99.0F, 99.0F}),
          "the ancestor's stale fidelity must be overwritten", "fid");

    // The stored ancestor fidelity must equal the canonical whole-tree DP over the
    // post-rebuild arena — the WholeTree scope recomputes every ancestor.
    core::Tree copy = tree;
    core::compute_fidelity_loss(copy, 2);
    CHECK(floats_approx(tree.node(0).fidelity, copy.node(0).fidelity),
          "the ancestor's fidelity must be fresh (WholeTree scope)", "fid");
}

// -----------------------------------------------------------------------------------
// G7 — per-node runtime-error isolation
// -----------------------------------------------------------------------------------

void run_per_node_error_isolation() {
    core::Tree tree = make_rebuild_tree();
    FakeEmbedder emb(2);
    // p1, p2 succeed; P's summarize (the LAST call) throws.
    FakeLLM llm({"s1", "s2", "!!!THROW!!!"});
    maintain::MaintainOptions opts;

    const maintain::ComponentRebuildResult res =
        maintain::rebuild_component(tree, emb, llm, opts, 1, {2, 3, 4, 5, 6, 7, 8, 9});

    CHECK(res.rebuilt && !res.skipped, "the rebuild must run", "iso");
    CHECK(res.errors == 1, "P's summarize runtime_error must be isolated and counted", "iso");
    CHECK(res.new_nodes == 3, "all three new internal nodes are materialized", "iso");
    CHECK(llm.call_count() == 3, "p1 + p2 + P = 3 summarize calls (the throw counts)", "iso");
    CHECK(tree.node(1).text == "P", "the failed P must be untouched (retried next pass)", "iso");
}

// -----------------------------------------------------------------------------------
// G8 — fail-fast guards (before any mutation or LLM call)
// -----------------------------------------------------------------------------------

void run_guards_fail_fast() {
    // P is a leaf -> std::logic_error.
    {
        core::Tree tree;
        core::Node leaf;
        leaf.text = "leaf";
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({0.0F, 0.0F});
        tree.add_node(std::move(leaf));
        tree.set_root(0);
        FakeEmbedder emb(2);
        FakeLLM llm({});
        const bool threw = throws_logic_error([&] {
            (void)maintain::rebuild_component(tree, emb, llm, maintain::MaintainOptions{}, 0, {0});
        });
        CHECK(threw, "P is a leaf -> std::logic_error", "guard");
        CHECK(llm.call_count() == 0, "the leaf guard must fire before any LLM call", "guard");
    }

    // P has no children -> std::logic_error.
    {
        core::Tree tree;
        core::Node p;
        p.text = "P";
        p.is_leaf = false;
        p.own_embedding = make_emb({0.0F, 0.0F});
        tree.add_node(std::move(p));
        tree.set_root(0);
        FakeEmbedder emb(2);
        FakeLLM llm({});
        const bool threw = throws_logic_error([&] {
            (void)maintain::rebuild_component(tree, emb, llm, maintain::MaintainOptions{}, 0, {});
        });
        CHECK(threw, "P with no children -> std::logic_error", "guard");
        CHECK(llm.call_count() == 0, "the childless guard must fire before any LLM call", "guard");
    }

    // endpoints empty -> std::logic_error.
    {
        core::Tree tree = make_below_floor_tree();
        FakeEmbedder emb(2);
        FakeLLM llm({});
        const bool threw = throws_logic_error([&] {
            (void)maintain::rebuild_component(tree, emb, llm, maintain::MaintainOptions{}, 1, {});
        });
        CHECK(threw, "empty endpoints -> std::logic_error", "guard");
        CHECK(llm.call_count() == 0, "the empty-endpoints guard must fire before any LLM call",
              "guard");
    }

    // embedder.dim() == 0 -> std::logic_error. Uses an 8-endpoint component so
    // the below-floor skip (Fix 3) does not short-circuit the dimension guard.
    {
        core::Tree tree = make_rebuild_tree();
        FakeEmbedder emb(0);
        FakeLLM llm({});
        const bool threw = throws_logic_error([&] {
            (void)maintain::rebuild_component(tree, emb, llm, maintain::MaintainOptions{}, 1,
                                              {2, 3, 4, 5, 6, 7, 8, 9});
        });
        CHECK(threw, "embedder.dim()==0 -> std::logic_error", "guard");
        CHECK(llm.call_count() == 0, "the dim guard must fire before any LLM call", "guard");
    }

    // endpoint own_embedding wrong dim -> std::logic_error. Uses an 8-endpoint
    // component so the below-floor skip does not short-circuit the dimension guard.
    {
        core::Tree tree = make_rebuild_tree();
        tree.node(2).own_embedding = make_emb({0.5F});  // wrong dim
        FakeEmbedder emb(2);
        FakeLLM llm({});
        const bool threw = throws_logic_error([&] {
            (void)maintain::rebuild_component(tree, emb, llm, maintain::MaintainOptions{}, 1,
                                              {2, 3, 4, 5, 6, 7, 8, 9});
        });
        CHECK(threw, "endpoint own_embedding wrong dim -> std::logic_error", "guard");
        CHECK(llm.call_count() == 0, "the own_embedding guard must fire before any LLM call",
              "guard");
    }

    // endpoint fidelity wrong dim -> std::logic_error. Uses an 8-endpoint
    // component so the below-floor skip does not short-circuit the dimension guard.
    {
        core::Tree tree = make_rebuild_tree();
        tree.node(2).fidelity = {0.5F};  // wrong dim
        FakeEmbedder emb(2);
        FakeLLM llm({});
        const bool threw = throws_logic_error([&] {
            (void)maintain::rebuild_component(tree, emb, llm, maintain::MaintainOptions{}, 1,
                                              {2, 3, 4, 5, 6, 7, 8, 9});
        });
        CHECK(threw, "endpoint fidelity wrong dim -> std::logic_error", "guard");
        CHECK(llm.call_count() == 0, "the fidelity guard must fire before any LLM call", "guard");
    }
}

}  // namespace

int main() {
    run_find_components_traversal();
    run_rebuild_partition_matches_cluster_hierarchy();
    run_endpoint_aware_rebuild();
    run_p_as_rebuilt_root();
    run_p_as_root_rebuild();
    run_below_floor_skip_and_retry();
    run_root_preserved_after_non_root_rebuild();
    run_ancestor_fidelity_fresh();
    run_per_node_error_isolation();
    run_guards_fail_fast();

    if (g_failures == 0) {
        std::printf("setr-maintain-component-rebuild-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-maintain-component-rebuild-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
