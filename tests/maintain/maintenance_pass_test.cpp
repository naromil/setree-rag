// maintenance_pass tests (ADR-0021) — the host-facing pass layer: the
// mutation-driven calibration-baseline refresh (lower-middle medians over
// internal nodes, persisted via the store), the read-only due_for_maintenance
// probe, and the 4-phase drain pass (run_maintenance_pass) with per-node
// runtime-error isolation and a single end-of-pass save, plus the
// trigger_maintain refresh-then-pass convenience.
//
// The pass (ADR-0021 procedure) is a 4-phase drain:
//   Phase 1 — refresh_baselines (always).
//   Phase 2 — structural phase: find_components (top-down, topmost-first,
//     loss-leg-only membership) then rebuild_component for each component at or
//     above min_component_size (default 5); below the floor the component is
//     skipped and retried next event.
//   Phase 3 — whole-tree compute_fidelity_loss FIRST, then
//     re_summarize_fidelity_pass (bottom-up, fidelity-leg gated).
//   Phase 4 — refresh_baselines only if the pass mutated.
// MaintainPassResult = {nodes_processed, components_found, components_rebuilt,
//   components_skipped, nodes_re_summarized, errors}.
//
// Zero-dependency assert harness (mirrors tests/maintain/insert_leaf_test.cpp and
// summarize_subtree_test.cpp): CHECK macro + main returning failure. A FakeEmbedder
// (map overrides + deterministic FNV-1a hash-seeded fallback) supplies the S1
// re-embed coordinates; a scripted FakeLLM with the "!!!THROW!!!" sentinel
// convention stands in for the Target LLM (a sentinel entry makes complete() throw
// std::runtime_error while still counting as a call) so mid-pass transport failures
// can be scripted. The persistence cases drive the REAL SqliteTreeStore against a
// temp file; a NoopTreeStore absorbs saves everywhere else. Fixtures are
// DP-consistent arenas; fidelity/loss are hand-set ONLY after compute_fidelity_loss
// (the DP would overwrite hand-set values; post-pass the DP is authoritative).

#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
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
#include "setr/core/tree_store.hpp"
#include "setr/maintain/cluster_hierarchy.hpp"
#include "setr/maintain/component_rebuild.hpp"
#include "setr/maintain/insert_leaf.hpp"
#include "setr/maintain/maintenance_pass.hpp"
#include "setr/maintain/target_llm.hpp"
#include "setr/store/sqlite_tree_store.hpp"

namespace core = setr::core;
namespace maintain = setr::maintain;
namespace store = setr::store;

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

// A dimension-stable embedder for the maintenance path: explicit `overrides` for the
// assertion texts whose coordinates a test controls, otherwise a deterministic
// FNV-1a-hash-seeded vector in [-1, 1) so nothing degenerates to all-zeros (which
// would flatten every similarity comparison).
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
// complete() throw std::runtime_error — a simulated transport failure mid-pass.
// The call still counts and the request is still recorded, exactly like a real
// network failure would be.
constexpr const char *kThrowSentinel = "!!!THROW!!!";

// A scripted TargetLLM: call i returns script[i]; a call past the end of the script
// falls back to the short in-budget default draft "ok" (a test that overshoots the
// intended call count degrades gracefully instead of throwing). A script entry equal
// to kThrowSentinel throws std::runtime_error("simulated transport failure") — the
// per-node error-isolation surface. Every request is copied so the tests can assert
// prompt shape and call order.
class FakeLLM : public maintain::TargetLLM {
  public:
    explicit FakeLLM(std::vector<std::string> script) : script_(std::move(script)) {}

    maintain::ChatResult complete(const maintain::ChatParams &params) const override {
        std::lock_guard<std::mutex> lock(requests_mutex_);
        requests_.push_back(params);
        const std::size_t i = call_count_++;
        if (i < script_.size() && script_[i] == kThrowSentinel) {
            throw std::runtime_error("simulated transport failure");
        }
        maintain::ChatResult result;
        result.content = (i < script_.size()) ? script_[i] : std::string("ok");
        return result;
    }

    std::size_t call_count() const { return call_count_.load(); }
    // Copies of every request, in call order, taken under the same lock that
    // guards complete()'s push (by value: a copy is the safe surface).
    std::vector<maintain::ChatParams> requests() const {
        std::lock_guard<std::mutex> lock(requests_mutex_);
        return requests_;
    }

    // How many scripted responses remain unconsumed (0 once the script is spent).
    std::size_t remaining() const {
        return (call_count_ < script_.size()) ? script_.size() - call_count_ : 0;
    }

  private:
    std::vector<std::string> script_;
    mutable std::atomic<std::size_t> call_count_{0};
    mutable std::vector<maintain::ChatParams> requests_;
    mutable std::mutex requests_mutex_;
};

// A TreeStore that absorbs saves without persisting — the abstract-interface test
// double for every case where persistence is not the thing under test.
class NoopTreeStore : public core::TreeStore {
  public:
    void save_tree(const core::Tree &) override {}
    core::Tree load_tree() const override {
        throw std::runtime_error("NoopTreeStore: load_tree unsupported in this test");
    }
    void save_calibration_baselines(float, float) override {}
    std::pair<float, float> load_calibration_baselines() const override { return {1.0F, 1.0F}; }
};

// A unique temp DB path under the system temp dir; removed on destruction (mirrors
// tests/store/sqlite_tree_store_test.cpp and insert_leaf_test.cpp).
struct TempDb {
    std::filesystem::path path;
    TempDb() {
        const std::string name = "setr_maintenance_pass_test_" +
                                 std::to_string(static_cast<unsigned long long>(::getpid())) + "_" +
                                 std::to_string(g_serial++);
        path = std::filesystem::temp_directory_path() / name;
    }
    ~TempDb() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    static int g_serial;
};
int TempDb::g_serial = 0;

// -----------------------------------------------------------------------------------
// Harness helpers
// -----------------------------------------------------------------------------------

bool floats_close(float a, float b) {
    return std::fabs(static_cast<double>(a) - static_cast<double>(b)) <= kTol;
}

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

bool cal_approx(const core::Calibration &a, const core::Calibration &b) {
    return floats_close(a.beta, b.beta) && a.tau == b.tau &&
           floats_close(a.loss_baseline, b.loss_baseline) &&
           floats_close(a.fidelity_baseline, b.fidelity_baseline);
}

std::size_t node_count(const core::Tree &t) {
    return t.size();
}

// A full-shape snapshot of a flat arena — every node's child set, text, fidelity and
// loss — used by the "tree not mutated" assertions: due_for_maintenance must leave
// the arena byte-for-byte identical.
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

// -----------------------------------------------------------------------------------
// Test fixtures
// -----------------------------------------------------------------------------------

// G1a/G2 arena — a 3-level tree with exactly three internal nodes (A's leaves are
// added before B, so B lands at arena id 4):
//   root(0) -> A(1) -> a1(2), a2(3)
//             B(4) -> b1(5), b2(6)
core::Tree make_three_level_tree() {
    core::Tree t;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(root));

    core::Node a;
    a.text = "A";
    a.is_leaf = false;
    a.own_embedding = make_emb({-1.0F, 0.0F});
    t.add_node(std::move(a));
    core::Node a1;
    a1.text = "a1 fact";
    a1.is_leaf = true;
    a1.own_embedding = make_emb({-2.0F, 0.0F});
    t.add_node(std::move(a1));
    core::Node a2;
    a2.text = "a2 fact";
    a2.is_leaf = true;
    a2.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(a2));

    core::Node b;
    b.text = "B";
    b.is_leaf = false;
    b.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(b));
    core::Node b1;
    b1.text = "b1 fact";
    b1.is_leaf = true;
    b1.own_embedding = make_emb({2.0F, 0.0F});
    t.add_node(std::move(b1));
    core::Node b2;
    b2.text = "b2 fact";
    b2.is_leaf = true;
    b2.own_embedding = make_emb({0.0F, 1.0F});
    t.add_node(std::move(b2));

    t.node(0).child_ids = {1, 4};
    t.node(1).child_ids = {2, 3};
    t.node(4).child_ids = {5, 6};
    t.set_root(0);
    return t;
}

// G1b arena — four internal nodes:
//   root(0) -> A(1) -> a1(4), a2(5)
//             B(2) -> b1(6), b2(7)
//             C(3) -> c1(8), c2(9)
core::Tree make_four_internal_tree() {
    core::Tree t;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(root));

    core::Node a;
    a.text = "A";
    a.is_leaf = false;
    a.own_embedding = make_emb({-1.0F, 0.0F});
    t.add_node(std::move(a));
    core::Node b;
    b.text = "B";
    b.is_leaf = false;
    b.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(b));
    core::Node c;
    c.text = "C";
    c.is_leaf = false;
    c.own_embedding = make_emb({0.0F, 1.0F});
    t.add_node(std::move(c));

    for (int i = 0; i < 6; ++i) {
        core::Node leaf;
        leaf.text = "fact";
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({static_cast<float>(i), 0.0F});
        t.add_node(std::move(leaf));
    }

    t.node(0).child_ids = {1, 2, 3};
    t.node(1).child_ids = {4, 5};
    t.node(2).child_ids = {6, 7};
    t.node(3).child_ids = {8, 9};
    t.set_root(0);
    return t;
}

// G6 arena — a SKEWED pass tree so the fresh medians stay low while one node's loss
// stays high (C1's leaves are added before C2, so C1's children are ids 2,3 and C2
// is id 4):
//   P(0, {0.5,0.5}) -> C1(1, {5.5,0.5}) -> L1(2, {1,0}), L2(3, {0,1})
//                      C2(4, {0.5,0.5}) -> D(5, {0.5,0.5}) -> L3(6, {1,0}), L4(7, {0,1})
// DP result — internal losses {C1: 5.0, C2: 0.0, D: 0.0, P: 2.5}, norms {5.0, 0, 0, 0};
// with depths {C1: 1, C2: 2, D: 1, P: 3} the PER-LEVEL losses are {C1: 2.5, C2: 0.0,
// D: 0.0, P: 0.625}: the loss median is sorted{0,0,0.625,2.5}[1] = 0 and the fidelity
// median is 0, so the refreshed baselines are (0, 0) and C1 (2.5 > 0) plus P
// (0.625 > 0) fire the gate — while a stale (100, 100) calibration would gate nothing.
//
// Under the ADR-0021 pass the lossy component is {P, endpoints {L1, L2, D}} — 3
// endpoints < min_component_size 5 — so the structural phase SKIPS it
// (components_found=1, components_skipped=1, components_rebuilt=0). The fidelity
// leg then re-summarizes C1 (norm 5.0 > 0); P's fidelity cancels to 0 after C1's
// re-summarize (mean of children's fidelities offsets its own drift), so P is not
// re-summarized.
core::Tree make_skewed_tree() {
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.5F, 0.5F});
    t.add_node(std::move(p));

    core::Node c1;
    c1.text = "C1";
    c1.is_leaf = false;
    c1.own_embedding = make_emb({5.5F, 0.5F});
    t.add_node(std::move(c1));
    core::Node l1;
    l1.text = "L1 fact";
    l1.is_leaf = true;
    l1.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(l1));
    core::Node l2;
    l2.text = "L2 fact";
    l2.is_leaf = true;
    l2.own_embedding = make_emb({0.0F, 1.0F});
    t.add_node(std::move(l2));

    core::Node c2;
    c2.text = "C2";
    c2.is_leaf = false;
    c2.own_embedding = make_emb({0.5F, 0.5F});
    t.add_node(std::move(c2));
    core::Node d;
    d.text = "D";
    d.is_leaf = false;
    d.own_embedding = make_emb({0.5F, 0.5F});
    t.add_node(std::move(d));
    core::Node l3;
    l3.text = "L3 fact";
    l3.is_leaf = true;
    l3.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(l3));
    core::Node l4;
    l4.text = "L4 fact";
    l4.is_leaf = true;
    l4.own_embedding = make_emb({0.0F, 1.0F});
    t.add_node(std::move(l4));

    t.node(0).child_ids = {1, 4};
    t.node(1).child_ids = {2, 3};
    t.node(4).child_ids = {5};
    t.node(5).child_ids = {6, 7};
    t.set_root(0);
    return t;
}

// G3b/G4 rebuild arena — a lossy leaf-parent P with 8 leaf children (4 at {1,0},
// 4 at {0,1}) plus a healthy sibling B, so the fresh loss median stays low while
// P's per-level loss breaches the gate:
//   root(0, {0,0}) -> P(1, {0.5,0.5}, loss 10) -> L1..L8 (ids 2..9)
//                     B(10, {0.5,0.5}) -> L9(11), L10(12)
// P's 8 leaf endpoints >= min_component_size 5, so the structural phase REBUILDS
// P's component (8 -> 2 -> 1, P not spliced away). P's own_embedding equals the
// mean of its (rebuilt) children's centroids, so P's fidelity is 0 after the
// rebuild — the fidelity leg does not re-summarize P, which lets the error-isolation
// test (G4) assert that a failed P stays untouched.
core::Tree make_rebuild_pass_tree() {
    core::Tree t;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.0F, 0.0F});
    root.loss = 0.0F;
    root.fidelity = {0.0F, 0.0F};
    root.subtree_depth = 2;
    t.add_node(std::move(root));

    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.5F, 0.5F});
    p.loss = 10.0F;
    p.fidelity = {0.0F, 0.0F};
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

    core::Node b;
    b.text = "B";
    b.is_leaf = false;
    b.own_embedding = make_emb({0.5F, 0.5F});
    b.loss = 0.0F;
    b.fidelity = {0.0F, 0.0F};
    b.subtree_depth = 1;
    t.add_node(std::move(b));
    core::Node l9;
    l9.text = "L9 fact";
    l9.is_leaf = true;
    l9.own_embedding = make_emb({1.0F, 0.0F});
    l9.fidelity = {0.0F, 0.0F};
    t.add_node(std::move(l9));
    core::Node l10;
    l10.text = "L10 fact";
    l10.is_leaf = true;
    l10.own_embedding = make_emb({0.0F, 1.0F});
    l10.fidelity = {0.0F, 0.0F};
    t.add_node(std::move(l10));

    t.node(0).child_ids = {1, 10};
    t.node(1).child_ids = {2, 3, 4, 5, 6, 7, 8, 9};
    t.node(10).child_ids = {11, 12};
    t.set_root(0);
    return t;
}

// The healthy-tree control — a genuinely healthy arena: the root's own_embedding
// equals the mean of its 7 leaf children, so after the DP every fidelity is 0 and
// nothing fires the gate (a tree whose root own_embedding differs from its
// children's mean would carry a non-zero fidelity and be re-summarized).
core::Tree make_healthy_tree() {
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({4.0F, 0.0F});
    p.loss = 0.0F;
    p.fidelity = {0.0F, 0.0F};
    t.add_node(std::move(p));
    for (std::size_t i = 1; i <= 7; ++i) {
        core::Node leaf;
        leaf.text = "leaf " + std::to_string(i) + " fact";
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({static_cast<float>(i), 0.0F});
        leaf.loss = 0.0F;
        leaf.fidelity = {0.0F, 0.0F};
        t.add_node(std::move(leaf));
    }
    std::vector<core::NodeId> children;
    children.reserve(7);
    for (std::size_t i = 1; i <= 7; ++i) {
        children.push_back(static_cast<core::NodeId>(i));
    }
    t.node(0).child_ids = std::move(children);
    t.set_root(0);
    return t;
}

// The acceptance-test base arena (the real-case 21b shape): a leaf-parent A whose
// own_embedding is far from its children, so greedy inserts into A inflate its loss
// above the baseline while the root stays healthy (its own_embedding is set to
// cancel the mean of its children's fidelities, and five moderate-loss siblings
// keep the loss median non-zero):
//   root(0, {0.417,0.583}) -> A(1, {1,0}) -> a1(2, {0,1}), a2(3, {0,1})
//                             B1..B5 (ids 4,7,10,13,16, own {0.6,0.4}) -> two leaves each
// A's leaf-centroid is {0,1}, so facts at {0,1} greedily descend into A; A absorbs
// them and its loss stays high (own {1,0} far from the {0,1} children). The root's
// per-level loss stays below the gate, so A is the TOPMOST lossy node — a
// leaf-endpoint component with 7 leaf endpoints.
core::Tree make_acceptance_base_tree() {
    core::Tree t;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.417F, 0.583F});
    t.add_node(std::move(root));

    core::Node a;
    a.text = "A";
    a.is_leaf = false;
    a.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(a));
    core::Node a1;
    a1.text = "a1 fact";
    a1.is_leaf = true;
    a1.own_embedding = make_emb({0.0F, 1.0F});
    t.add_node(std::move(a1));
    core::Node a2;
    a2.text = "a2 fact";
    a2.is_leaf = true;
    a2.own_embedding = make_emb({0.0F, 1.0F});
    t.add_node(std::move(a2));

    for (int i = 1; i <= 5; ++i) {
        core::Node b;
        b.text = "B" + std::to_string(i);
        b.is_leaf = false;
        b.own_embedding = make_emb({0.6F, 0.4F});
        t.add_node(std::move(b));
        core::Node l1;
        l1.text = "b" + std::to_string(i) + "a fact";
        l1.is_leaf = true;
        l1.own_embedding = make_emb({1.0F, 0.0F});
        t.add_node(std::move(l1));
        core::Node l2;
        l2.text = "b" + std::to_string(i) + "b fact";
        l2.is_leaf = true;
        l2.own_embedding = make_emb({0.0F, 1.0F});
        t.add_node(std::move(l2));
    }

    t.node(0).child_ids = {1, 4, 7, 10, 13, 16};
    t.node(1).child_ids = {2, 3};
    t.node(4).child_ids = {5, 6};
    t.node(7).child_ids = {8, 9};
    t.node(10).child_ids = {11, 12};
    t.node(13).child_ids = {14, 15};
    t.node(16).child_ids = {17, 18};
    t.set_root(0);
    return t;
}

// -----------------------------------------------------------------------------------
// G1 — refresh_baselines: lower-middle medians over internal nodes, persisted
// -----------------------------------------------------------------------------------

void run_refresh_baselines_medians_and_persistence() {
    // (a) Odd count: three internals with ||fidelity|| {0.5, 1.5, 2.5} and loss
    // {1.0, 2.0, 4.0} -> medians 1.5 and 2.0, persisted to the real store, with
    // beta/tau preserved.
    {
        const TempDb db;
        store::SqliteTreeStore store(db.path);
        core::Tree tree = make_three_level_tree();
        core::compute_fidelity_loss(tree, 2);  // DP-honest baseline first
        // Then hand-set the internal nodes' state (root=0, A=1, B=4) — the DP would
        // overwrite these.
        tree.node(0).fidelity = {0.5F, 0.0F};
        tree.node(0).loss = 1.0F;
        tree.node(1).fidelity = {1.5F, 0.0F};
        tree.node(1).loss = 2.0F;
        tree.node(4).fidelity = {2.5F, 0.0F};
        tree.node(4).loss = 4.0F;

        const core::Calibration in{0.7F, 0.9F, 1.0F, 1.0F};
        const core::Calibration out = maintain::refresh_baselines(tree, store, in);

        CHECK(floats_close(out.loss_baseline, 2.0F),
              "odd count: loss median of {1.0, 2.0, 4.0} must be 2.0", "g1a");
        CHECK(floats_close(out.fidelity_baseline, 1.5F),
              "odd count: ||fidelity|| median of {0.5, 1.5, 2.5} must be 1.5", "g1a");
        CHECK(floats_close(out.beta, 0.7F) && out.tau.has_value() && floats_close(*out.tau, 0.9F),
              "beta/tau must survive the refresh untouched", "g1a");
        const auto stored = store.load_calibration_baselines();
        CHECK(floats_close(stored.first, 2.0F) && floats_close(stored.second, 1.5F),
              "the refresh must persist (2.0, 1.5) to the store", "g1a");
    }

    // (a2) Depth-normalized loss baseline (Option B): refresh_baselines collects
    // the PER-LEVEL loss of every internal node. The same raw losses {1.0, 2.0,
    // 4.0} at subtree_depth {0, 1, 3} normalize to per-level {1.0, 1.0, 1.0} —
    // the median is 1.0, NOT the raw-loss median 2.0. The baseline must share
    // the per-level convention of the gates that consume it.
    {
        const TempDb db;
        store::SqliteTreeStore store(db.path);
        core::Tree tree = make_three_level_tree();
        core::compute_fidelity_loss(tree, 2);  // DP-honest baseline first
        // Then hand-set the internal nodes' state (root=0, A=1, B=4) — the DP
        // would overwrite these; subtree_depth is set explicitly.
        tree.node(0).fidelity = {0.5F, 0.0F};
        tree.node(0).loss = 1.0F;
        tree.node(0).subtree_depth = 0;
        tree.node(1).fidelity = {1.5F, 0.0F};
        tree.node(1).loss = 2.0F;
        tree.node(1).subtree_depth = 1;
        tree.node(4).fidelity = {2.5F, 0.0F};
        tree.node(4).loss = 4.0F;
        tree.node(4).subtree_depth = 3;

        const core::Calibration in{0.7F, 0.9F, 1.0F, 1.0F};
        const core::Calibration out = maintain::refresh_baselines(tree, store, in);

        CHECK(floats_close(out.loss_baseline, 1.0F),
              "per-level losses {1.0, 1.0, 1.0} must median to 1.0 (not the raw 2.0)", "g1a-depth");
        CHECK(floats_close(out.fidelity_baseline, 1.5F),
              "||fidelity|| median of {0.5, 1.5, 2.5} must stay 1.5", "g1a-depth");
        const auto stored = store.load_calibration_baselines();
        CHECK(floats_close(stored.first, 1.0F) && floats_close(stored.second, 1.5F),
              "the refresh must persist (1.0, 1.5) to the store", "g1a-depth");
    }

    // (b) Even count: four internals with ||fidelity|| {0.5, 1.5, 2.5, 3.5}. The
    // documented convention is the LOWER-middle median: sort ascending and take index
    // (n-1)/2 — for n=4 that is sorted[1] = 1.5 (NOT the upper middle 2.5; the
    // maintenance_pass.cpp header documents the same convention as the flatten
    // median). We assert what the implementation does.
    {
        const TempDb db;
        store::SqliteTreeStore store(db.path);
        core::Tree tree = make_four_internal_tree();
        core::compute_fidelity_loss(tree, 2);
        tree.node(0).fidelity = {0.5F, 0.0F};
        tree.node(0).loss = 0.0F;
        tree.node(1).fidelity = {1.5F, 0.0F};
        tree.node(1).loss = 0.0F;
        tree.node(2).fidelity = {2.5F, 0.0F};
        tree.node(2).loss = 0.0F;
        tree.node(3).fidelity = {3.5F, 0.0F};
        tree.node(3).loss = 0.0F;

        const core::Calibration in{0.7F, 0.9F, 1.0F, 1.0F};
        const core::Calibration out = maintain::refresh_baselines(tree, store, in);

        CHECK(floats_close(out.fidelity_baseline, 1.5F),
              "even count: lower-middle index (4-1)/2 = 1 -> sorted[1] = 1.5", "g1b");
        CHECK(floats_close(out.loss_baseline, 0.0F),
              "even count: loss median of {0, 0, 0, 0} must be 0", "g1b");
        CHECK(floats_close(out.beta, 0.7F) && out.tau.has_value() && floats_close(*out.tau, 0.9F),
              "beta/tau must survive the even-count refresh too", "g1b");
        const auto stored = store.load_calibration_baselines();
        CHECK(floats_close(stored.first, 0.0F) && floats_close(stored.second, 1.5F),
              "the even-count medians must be persisted", "g1b");
    }
}

// (c) An empty tree has no median: refresh returns cal unchanged and never writes.
// The pass layer also handles the empty tree: run_maintenance_pass returns an empty
// result, makes no LLM calls, and still persists (harmlessly) the empty arena.
// (d) A tree with NO internal nodes (a single leaf root) has no median either:
// unchanged cal, no write.
void run_refresh_baselines_empty_and_leaf_only() {
    const core::Calibration in{0.7F, 0.9F, 1.0F, 1.0F};
    {
        const TempDb db;
        {
            store::SqliteTreeStore store(db.path);
            core::Tree tree;
            const core::Calibration out = maintain::refresh_baselines(tree, store, in);
            CHECK(cal_approx(out, in), "empty tree: cal must be returned unchanged", "g1c");
            const auto stored = store.load_calibration_baselines();
            CHECK(floats_close(stored.first, 1.0F) && floats_close(stored.second, 1.0F),
                  "empty tree: the store must still hold the (1.0, 1.0) defaults — "
                  "no write happened",
                  "g1c");

            // The empty pass: no throw, an all-zero result, no LLM calls, and the
            // empty arena IS persisted (replace-all semantics — the store ends up
            // with no nodes, which load_tree reports loudly).
            FakeEmbedder emb(2);
            FakeLLM llm({});
            const maintain::MaintainPassResult pr = maintain::run_maintenance_pass(
                tree, emb, llm, store, in, maintain::MaintainOptions{});
            CHECK(pr.nodes_processed == 0 && pr.components_found == 0 &&
                      pr.components_rebuilt == 0 && pr.components_skipped == 0 &&
                      pr.nodes_re_summarized == 0 && pr.errors == 0,
                  "empty tree: the pass must return an empty result", "g1c");
            CHECK(llm.call_count() == 0, "empty tree: the pass must never call the LLM", "g1c");
        }
        {
            // Reopen the same db with a fresh connection (the writer closed above):
            // the empty pass persisted an EMPTY set, which load_tree reports loudly.
            store::SqliteTreeStore reader(db.path);
            bool threw = false;
            try {
                (void)reader.load_tree();
            } catch (const std::runtime_error &) {
                threw = true;
            }
            CHECK(threw,
                  "the empty pass must persist the empty arena (load_tree reports "
                  "no nodes)",
                  "g1c");
        }
    }

    {
        const TempDb db;
        store::SqliteTreeStore store(db.path);
        core::Tree tree;
        core::Node lone;
        lone.text = "sole assertion";
        lone.is_leaf = true;
        lone.own_embedding = make_emb({1.0F, 2.0F});
        tree.add_node(std::move(lone));
        tree.set_root(0);

        const core::Calibration out = maintain::refresh_baselines(tree, store, in);
        CHECK(cal_approx(out, in), "leaf-only tree: no internal nodes -> cal returned unchanged",
              "g1d");
        const auto stored = store.load_calibration_baselines();
        CHECK(floats_close(stored.first, 1.0F) && floats_close(stored.second, 1.0F),
              "leaf-only tree: the store must keep the defaults — no write", "g1d");
    }
}

// -----------------------------------------------------------------------------------
// G2 — due_for_maintenance: the read-only gate probe
// -----------------------------------------------------------------------------------

void run_due_for_maintenance() {
    {
        // Exactly two of the three internals pass the 0.1/0.1-baseline gate
        // (threshold 0.2): A(1) with norm 1.0 and B(4) with norm 0.9; the root's
        // norm 0.05 stays below. Losses are 0, so the loss leg never fires.
        core::Tree tree = make_three_level_tree();
        core::compute_fidelity_loss(tree, 2);
        tree.node(0).fidelity = {0.05F, 0.0F};
        tree.node(0).loss = 0.0F;
        tree.node(1).fidelity = {1.0F, 0.0F};
        tree.node(1).loss = 0.0F;
        tree.node(4).fidelity = {0.9F, 0.0F};
        tree.node(4).loss = 0.0F;

        const core::Calibration cal{1.0F, 1.0F, 0.1F, 0.1F};
        const maintain::MaintainOptions opts;
        const TreeSnapshot before = snapshot_tree(tree, node_count(tree));

        const std::vector<core::NodeId> due = maintain::due_for_maintenance(tree, cal, opts);

        CHECK(due == std::vector<core::NodeId>({1, 4}),
              "the two gate-passing internals must be returned in ASCENDING NodeId "
              "order",
              "g2");
        CHECK(due.size() == 2, "exactly two nodes due", "g2");
        for (const core::NodeId id : due) {
            CHECK(!tree.node(id).is_leaf, "leaves must never be due for maintenance", "g2");
        }
        CHECK(snapshot_equal(before, snapshot_tree(tree, node_count(tree))),
              "due_for_maintenance must be read-only: the arena is untouched", "g2");
    }

    {
        core::Tree empty;
        const core::Calibration cal{1.0F, 1.0F, 0.1F, 0.1F};
        const std::vector<core::NodeId> due =
            maintain::due_for_maintenance(empty, cal, maintain::MaintainOptions{});
        CHECK(due.empty(), "an empty tree has nothing due", "g2-empty");
    }
}

// -----------------------------------------------------------------------------------
// G2b — due_for_maintenance arity leg removed (ADR-0017 §7): an internal node
// holding more than 7 children with healthy metrics is NOT due — the arity leg
// was removed, so only the loss/fidelity legs gate.
// -----------------------------------------------------------------------------------

// G7 due arena — the arity-leg probe shape: root(0) holds its children in the
// DELIBERATELY non-ascending order {2, 1, 3}, so the DFS collect order (root, 2,
// 12..19, 1, 4..11, 3, 20..26) differs from id order and the probe's ascending
// sort is what the test pins:
//   node 1 (8 leaves 4..11)  — over the cap: due, all metrics healthy
//   node 2 (8 leaves 12..19) — over the cap: due, all metrics healthy
//   node 3 (7 leaves 20..26) — exactly at the cap: NOT due
core::Tree make_arity_due_tree() {
    core::Tree t;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.0F, 0.0F});
    root.loss = 0.0F;
    root.fidelity = {0.0F, 0.0F};
    t.add_node(std::move(root));

    for (std::size_t i = 1; i <= 3; ++i) {
        core::Node internal;
        internal.text = "N" + std::to_string(i);
        internal.is_leaf = false;
        internal.own_embedding = make_emb({0.0F, 0.0F});
        internal.loss = 0.0F;
        internal.fidelity = {0.0F, 0.0F};
        t.add_node(std::move(internal));
    }

    // 8 leaves for node 1 (ids 4..11), 8 for node 2 (ids 12..19), 7 for node 3
    // (ids 20..26).
    const std::array<std::size_t, 3> child_counts{8, 8, 7};
    std::size_t leaf_id = 4;
    for (std::size_t i = 0; i < 3; ++i) {
        std::vector<core::NodeId> children;
        for (std::size_t k = 0; k < child_counts[i]; ++k) {
            core::Node leaf;
            leaf.text = "leaf";
            leaf.is_leaf = true;
            leaf.own_embedding = make_emb({static_cast<float>(leaf_id), 0.0F});
            leaf.loss = 0.0F;
            leaf.fidelity = {0.0F, 0.0F};
            t.add_node(std::move(leaf));
            children.push_back(static_cast<core::NodeId>(leaf_id));
            ++leaf_id;
        }
        t.node(static_cast<core::NodeId>(i + 1)).child_ids = std::move(children);
    }

    t.node(0).child_ids = {2, 1, 3};
    t.set_root(0);
    return t;
}

void run_due_for_maintenance_arity() {
    core::Tree tree = make_arity_due_tree();
    const core::Calibration cal;           // loss_baseline 1, fidelity_baseline 1
    const maintain::MaintainOptions opts;  // lambda_loss 2, lambda_fid 2
    const TreeSnapshot before = snapshot_tree(tree, node_count(tree));

    const std::vector<core::NodeId> due = maintain::due_for_maintenance(tree, cal, opts);

    // All three internals have healthy metrics (loss 0, fidelity 0): with the
    // arity leg removed, none are due — a wide node is not a budget hazard.
    CHECK(due.empty(), "8-child internals with healthy metrics must NOT be due (arity leg removed)",
          "arity-due");
    CHECK(snapshot_equal(before, snapshot_tree(tree, node_count(tree))),
          "due_for_maintenance must be read-only: the arena is untouched", "arity-due");
}

// -----------------------------------------------------------------------------------
// G3 — run_maintenance_pass end-to-end + persistence (skewed tree: skip + fidelity
// leg)
// -----------------------------------------------------------------------------------

void run_maintenance_pass_end_to_end() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        core::Tree tree = make_skewed_tree();
        core::compute_fidelity_loss(tree, 2);
        core::compute_subtree_depths(tree);
        FakeEmbedder emb(2);
        emb.overrides["bad1"] = {5.5F, 0.5F};
        emb.overrides["bad2"] = {5.5F, 0.5F};
        FakeLLM llm({"bad1", "bad2"});
        const core::Calibration cal{1.0F, 1.0F, 0.0F, 0.0F};  // fresh (0, 0) baselines
        const maintain::MaintainOptions opts;

        const maintain::MaintainPassResult res =
            maintain::run_maintenance_pass(tree, emb, llm, store, cal, opts);

        // The lossy component {P, endpoints {L1, L2, D}} has 3 endpoints < 5, so
        // the structural phase SKIPS it (ADR-0021 Decision 12).
        CHECK(res.components_found == 1, "one lossy component (P's region)", "g3a");
        CHECK(res.components_skipped == 1, "3 endpoints < min_component_size 5 -> skipped", "g3a");
        CHECK(res.components_rebuilt == 0, "nothing rebuilt", "g3a");
        // nodes_processed = 2 component nodes (P + C1) + 1 re-summarized (C1).
        CHECK(res.nodes_processed == 3, "2 component nodes + 1 re-summarized", "g3a");
        CHECK(res.nodes_re_summarized == 1, "C1's fidelity leg fires (norm 5.0 > 0)", "g3a");
        CHECK(res.errors == 0, "no isolated errors", "g3a");
        CHECK(llm.call_count() == 1, "only C1's re-summarize calls the LLM", "g3a");
        CHECK(tree.node(1).text == "bad1", "C1's re-summarized draft is stored", "g3a");
        CHECK(floats_approx(tree.node(1).own_embedding.values, {5.5F, 0.5F}),
              "C1's re-summarized draft must be re-embedded into the arena", "g3a");
        CHECK(tree.node(0).text == "P",
              "P is untouched (its fidelity cancels to 0 after C1's re-summarize)", "g3a");
    }

    // Reopen the same db with a fresh connection: the pass's single end-of-pass
    // save must have persisted the partial progress.
    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(!loaded.empty() && node_count(loaded) == 8, "reloaded tree must be the full 8-node arena",
          "g3a");
    CHECK(loaded.node(1).text == "bad1", "C1's re-summarized draft must round-trip", "g3a");
    CHECK(loaded.node(0).text == "P", "P's untouched text must round-trip too", "g3a");

    // The reloaded arena must stay DP-valid (the whole-tree recompute must not
    // throw over it).
    core::Tree mutable_loaded = loaded;
    core::compute_fidelity_loss(mutable_loaded, 2);
    CHECK(true, "compute_fidelity_loss over the reloaded tree must not throw", "g3a");
}

// -----------------------------------------------------------------------------------
// G3b — run_maintenance_pass rebuild path: a lossy leaf-parent with >= 5 leaf
// endpoints is rebuilt, and the rebuilt region's partition equals cluster_hierarchy
// over the same endpoints.
// -----------------------------------------------------------------------------------

void run_maintenance_pass_rebuild() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        core::Tree tree = make_rebuild_pass_tree();
        FakeEmbedder emb(2);
        FakeLLM llm({"s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9"});
        const core::Calibration cal{1.0F, 1.0F, 1.0F, 1.0F};
        const maintain::MaintainOptions opts;

        const maintain::MaintainPassResult res =
            maintain::run_maintenance_pass(tree, emb, llm, store, cal, opts);

        CHECK(res.components_found == 1, "one lossy component (P)", "g3b");
        CHECK(res.components_rebuilt == 1, "P's 8-leaf component is rebuilt", "g3b");
        CHECK(res.components_skipped == 0, "8 endpoints >= 5 -> not skipped", "g3b");
        // nodes_processed = 1 component node (P) + 5 re-summarized (the 3 new
        // internals + P + root).
        CHECK(res.nodes_processed == 6, "1 component node + 5 re-summarized", "g3b");
        CHECK(res.nodes_re_summarized == 5, "the new internals + P + root re-summarized", "g3b");
        CHECK(res.errors == 0, "no isolated errors", "g3b");
        CHECK(llm.call_count() == 9, "4 rebuild summarizes + 5 fidelity re-summarizes", "g3b");

        // The rebuild splices a new hierarchy under P: P's only child is the new
        // hierarchy root, and the tree root is preserved (P is not spliced away —
        // the 8-leaf component converges to a multi-node hierarchy).
        const core::NodeId new_root = tree.node(1).child_ids[0];
        CHECK(tree.node(1).child_ids.size() == 1, "P's children become the new hierarchy root",
              "g3b");
        CHECK(!tree.node(new_root).is_leaf, "the new hierarchy root is internal", "g3b");
        CHECK(tree.root() == 0, "a non-root rebuild preserves the tree root", "g3b");

        // The rebuilt region's partition equals cluster_hierarchy over the same 8
        // leaf endpoints (modulo arena ids) — the ADR-0021 acceptance claim.
        core::Tree fresh;
        std::vector<core::NodeId> members;
        std::vector<core::Embedding> centroids;
        for (core::NodeId e = 2; e <= 9; ++e) {
            core::Node leaf;
            leaf.text = "x";
            leaf.is_leaf = true;
            leaf.own_embedding = tree.node(e).own_embedding;
            leaf.fidelity = {0.0F, 0.0F};
            core::Embedding centroid = leaf.own_embedding;
            const core::NodeId id = fresh.add_node(std::move(leaf));
            members.push_back(id);
            centroids.push_back(centroid);
        }
        const maintain::ClusterHierarchyResult ch =
            maintain::cluster_hierarchy(fresh, members, centroids, opts.resolution, 32, 2);
        CHECK(canonical_shape(tree, new_root) == canonical_shape(fresh, ch.root),
              "the rebuilt region's partition must equal cluster_hierarchy over the "
              "same leaf endpoints (modulo arena ids)",
              "g3b");
    }
}

// -----------------------------------------------------------------------------------
// G3c — mutation-driven calibration (ADR-0006 §1/§2a): run_maintenance_pass's
// Phase 1 always refreshes, so after a pass over a REAL store the store holds the
// tree's fresh medians (not the (1.0, 1.0) defaults).
// -----------------------------------------------------------------------------------
void run_maintenance_pass_refreshes_baselines() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        core::Tree tree = make_three_level_tree();
        core::compute_fidelity_loss(tree, 2);
        core::compute_subtree_depths(tree);
        // Hand-set the internal nodes' state (root=0, A=1, B=4) — the DP would
        // overwrite these.
        tree.node(0).fidelity = {0.5F, 0.0F};
        tree.node(0).loss = 1.0F;
        tree.node(1).fidelity = {1.5F, 0.0F};
        tree.node(1).loss = 2.0F;
        tree.node(4).fidelity = {2.5F, 0.0F};
        tree.node(4).loss = 4.0F;

        // A stale (100, 100) calibration gates nothing (per-level losses 1/3, 1.0,
        // 2.0 and norms 0.5, 1.5, 2.5 are all << 200), so the pass walks the tree
        // without processing a node or calling the LLM.
        FakeEmbedder emb(2);
        FakeLLM llm({});
        const core::Calibration cal{1.0F, 1.0F, 100.0F, 100.0F};

        const maintain::MaintainPassResult res =
            maintain::run_maintenance_pass(tree, emb, llm, store, cal, maintain::MaintainOptions{});

        CHECK(res.nodes_processed == 0 && res.errors == 0,
              "the stale calibration must gate nothing", "g3c");
        CHECK(llm.call_count() == 0, "no gated node -> no LLM call", "g3c");

        // Phase 1 always refreshes: the store holds the tree's fresh medians —
        // per-level losses {1/3, 1.0, 2.0} (depths root=2, A=1, B=1) -> lower-middle
        // median 1.0; norms {0.5, 1.5, 2.5} -> median 1.5.
        const auto stored = store.load_calibration_baselines();
        CHECK(floats_close(stored.first, 1.0F) && floats_close(stored.second, 1.5F),
              "Phase 1 must persist the refreshed medians (1.0, 1.5)", "g3c");
    }
}

// -----------------------------------------------------------------------------------
// G4 — per-node error isolation: a mid-rebuild transport failure is caught, counted,
// and does not touch the failed node; the rest of the pass completes.
// -----------------------------------------------------------------------------------

void run_per_node_error_isolation() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        core::Tree tree = make_rebuild_pass_tree();
        FakeEmbedder emb(2);
        // The rebuild summarizes the new internals (13, 14, 15) then P; P's
        // summarize (the 4th rebuild call) throws. The fidelity leg then
        // re-summarizes with the "ok" fallback.
        FakeLLM llm({"s1", "s2", "s3", "!!!THROW!!!"});
        const core::Calibration cal{1.0F, 1.0F, 1.0F, 1.0F};
        const maintain::MaintainOptions opts;

        const maintain::MaintainPassResult res =
            maintain::run_maintenance_pass(tree, emb, llm, store, cal, opts);

        CHECK(res.errors == 1, "P's summarize runtime_error must be isolated and counted", "g4");
        CHECK(res.components_rebuilt == 1, "the rebuild still runs", "g4");
        // P's summarize throws, so P's own_embedding stays {0.5,0.5} and its fidelity
        // is 0 after the rebuild — the fidelity leg does not re-summarize P.
        CHECK(res.nodes_processed == 5, "1 component node + 4 re-summarized", "g4");
        CHECK(res.nodes_re_summarized == 4, "the new internals + root re-summarized (not P)", "g4");
        CHECK(llm.call_count() == 8, "4 rebuild calls (the throw counts) + 4 fidelity calls", "g4");
        CHECK(tree.node(1).text == "P", "the failed P must be untouched (retried next pass)", "g4");
    }

    // The end-of-pass save persists partial progress: the rebuilt hierarchy is
    // saved even with an isolated error.
    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(!loaded.empty(), "the pass must persist even with an isolated error", "g4");
    CHECK(loaded.node(1).text == "P", "the failed P's text must round-trip unchanged", "g4");
}

// -----------------------------------------------------------------------------------
// G5 — corruption propagates: a std::logic_error (compute_fidelity_loss's
// childless-internal guard) is NOT caught by the pass — a corrupted arena fails
// loudly.
// -----------------------------------------------------------------------------------

void run_corruption_propagates() {
    core::Tree tree;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.0F, 0.0F});
    tree.add_node(std::move(root));
    core::Node c1;
    c1.text = "orphan";
    c1.is_leaf = false;
    c1.own_embedding = make_emb({0.0F, 0.0F});
    c1.fidelity = {1.0F, 0.0F};  // norm 1.0 > 2 * 0.1 -> the gate fires on it
    tree.add_node(std::move(c1));
    tree.node(0).child_ids = {1};
    tree.set_root(0);

    FakeEmbedder emb(2);
    FakeLLM llm({"whatever"});
    NoopTreeStore store;
    const core::Calibration cal{1.0F, 1.0F, 0.1F, 0.1F};

    const bool threw = throws_logic_error([&] {
        (void)maintain::run_maintenance_pass(tree, emb, llm, store, cal,
                                             maintain::MaintainOptions{});
    });
    CHECK(threw, "a childless internal must throw std::logic_error THROUGH the pass", "g5");
    CHECK(llm.call_count() == 0, "the corruption must be caught before any LLM call", "g5");
    CHECK(tree.node(1).text == "orphan", "a rejected pass must not mutate the tree", "g5");
}

// -----------------------------------------------------------------------------------
// G6 — trigger_maintain: refresh the baselines FIRST, then run the pass with the
// fresh calibration (a stale 100/100 calibration would gate nothing).
// -----------------------------------------------------------------------------------

void run_trigger_maintain_refresh_then_pass() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        core::Tree tree = make_skewed_tree();
        core::compute_fidelity_loss(tree, 2);
        core::compute_subtree_depths(tree);
        FakeEmbedder emb(2);
        emb.overrides["bad1"] = {5.5F, 0.5F};
        emb.overrides["bad2"] = {5.5F, 0.5F};
        FakeLLM llm({"bad1", "bad2"});
        const core::Calibration stale{0.7F, 0.9F, 100.0F, 100.0F};

        const maintain::MaintainPassResult res =
            maintain::trigger_maintain(tree, emb, llm, store, stale, maintain::MaintainOptions{});

        // The refreshed medians: losses {0, 0, 2.5, 5.0} -> lower-middle 0;
        // norms {0, 0, 0, 5.0} -> 0. Under the stale 100/100 calibration nothing
        // would fire; under (0, 0) C1 (loss 5.0) and P (loss 2.5) are gated.
        const auto stored = store.load_calibration_baselines();
        CHECK(!(floats_close(stored.first, 100.0F) && floats_close(stored.second, 100.0F)),
              "the stale baselines must be overwritten by the refresh", "g6");
        CHECK(floats_close(stored.first, 0.0F) && floats_close(stored.second, 0.0F),
              "the store must hold the fresh medians (0, 0)", "g6");

        // The lossy component {P, endpoints {L1, L2, D}} has 3 endpoints < 5, so
        // the structural phase skips it; the fidelity leg re-summarizes C1.
        CHECK(res.components_found == 1, "one lossy component (P's region)", "g6");
        CHECK(res.components_skipped == 1, "3 endpoints < min_component_size 5 -> skipped", "g6");
        CHECK(res.components_rebuilt == 0, "nothing rebuilt", "g6");
        CHECK(res.nodes_processed == 3, "2 component nodes + 1 re-summarized", "g6");
        CHECK(res.nodes_re_summarized == 1, "C1's fidelity leg fires", "g6");
        CHECK(res.errors == 0, "no isolated errors", "g6");
        CHECK(llm.call_count() == 1, "only C1's re-summarize calls the LLM", "g6");
        CHECK(tree.node(1).text == "bad1", "C1's re-summarized draft is stored", "g6");
        CHECK(tree.node(0).text == "P", "P is untouched", "g6");
    }

    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(!loaded.empty() && node_count(loaded) == 8,
          "the pass result must be persisted (8-node arena)", "g6");
    CHECK(loaded.node(1).text == "bad1", "the persisted tree must carry C1's new summary", "g6");
}

// The healthy-tree control: a genuinely healthy arena (root own_embedding = mean of
// its children) fires nothing — the pass walks it, processes zero nodes, never calls
// the LLM, and leaves the arena byte-for-byte identical.
void run_maintenance_pass_healthy_tree_untouched() {
    core::Tree tree = make_healthy_tree();
    FakeEmbedder emb(2);
    FakeLLM llm({});
    NoopTreeStore store;
    const core::Calibration cal;
    const maintain::MaintainOptions opts;
    const TreeSnapshot before = snapshot_tree(tree, node_count(tree));

    const maintain::MaintainPassResult res =
        maintain::run_maintenance_pass(tree, emb, llm, store, cal, opts);

    CHECK(res.nodes_processed == 0 && res.components_found == 0 && res.components_rebuilt == 0 &&
              res.components_skipped == 0 && res.nodes_re_summarized == 0 && res.errors == 0,
          "a healthy tree must produce an all-zero pass result", "healthy");
    CHECK(llm.call_count() == 0, "a healthy tree must never call the LLM", "healthy");
    CHECK(snapshot_equal(before, snapshot_tree(tree, node_count(tree))),
          "a healthy tree must pass through untouched", "healthy");
}

// -----------------------------------------------------------------------------------
// G7 — the ADR-0021 acceptance test: greedy inserts into ONE region inflate its
// loss above the baseline (the real-case 21b shape); the pass rebuilds that region,
// and the rebuilt region's partition equals cluster_hierarchy over the same leaf
// endpoints (modulo arena ids and id-order tie-breaking).
// -----------------------------------------------------------------------------------

void run_acceptance_rebuild_partition_matches_build() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        core::Tree tree = make_acceptance_base_tree();
        core::compute_fidelity_loss(tree, 2);
        core::compute_subtree_depths(tree);
        FakeEmbedder emb(2);
        emb.overrides["a1 fact"] = {0.0F, 1.0F};
        emb.overrides["a2 fact"] = {0.0F, 1.0F};
        for (int i = 1; i <= 5; ++i) {
            emb.overrides["b" + std::to_string(i) + "a fact"] = {1.0F, 0.0F};
            emb.overrides["b" + std::to_string(i) + "b fact"] = {0.0F, 1.0F};
        }
        for (int i = 1; i <= 5; ++i) {
            emb.overrides["new fact " + std::to_string(i)] = {0.0F, 1.0F};
        }

        // Greedily insert a batch into ONE region (A): every fact at {0,1} descends
        // into A (its leaf-centroid is {0,1}), inflating A's loss above the baseline
        // while the root stays healthy.
        for (int i = 1; i <= 5; ++i) {
            const maintain::InsertResult ins =
                maintain::insert_leaf(tree, emb, store, "new fact " + std::to_string(i));
            CHECK(ins.affected_path[0] == 1, "every inserted fact must descend into A (id 1)",
                  "accept");
        }

        // The drifted region A is now the TOPMOST lossy node — a leaf-endpoint
        // component with 7 leaf endpoints (a1, a2 + the 5 inserted facts).
        const core::Calibration cal{1.0F, 1.0F, 1.0F, 1.0F};
        const maintain::MaintainOptions opts;
        const core::Calibration fresh = maintain::refresh_baselines(tree, store, cal);
        const std::vector<maintain::Component> comps = maintain::find_components(tree, fresh, opts);
        CHECK(comps.size() == 1 && comps[0].topmost == 1,
              "the drifted region A must be the single topmost lossy component", "accept");
        CHECK(comps[0].endpoints.size() == 7, "A must have 7 leaf endpoints", "accept");

        // Run the pass: A's component (7 endpoints >= 5) is rebuilt.
        FakeLLM llm({"s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10"});
        const maintain::MaintainPassResult res =
            maintain::run_maintenance_pass(tree, emb, llm, store, cal, opts);
        CHECK(res.components_found == 1 && res.components_rebuilt == 1,
              "A's component must be rebuilt", "accept");

        // The rebuilt region's partition equals cluster_hierarchy over the same 7
        // leaf endpoints (modulo arena ids and id-order tie-breaking).
        const core::NodeId new_root = tree.node(1).child_ids[0];
        core::Tree fresh_tree;
        std::vector<core::NodeId> members;
        std::vector<core::Embedding> centroids;
        for (const core::NodeId e : comps[0].endpoints) {
            core::Node leaf;
            leaf.text = "x";
            leaf.is_leaf = true;
            leaf.own_embedding = tree.node(e).own_embedding;
            leaf.fidelity = {0.0F, 0.0F};
            core::Embedding centroid = leaf.own_embedding;
            const core::NodeId id = fresh_tree.add_node(std::move(leaf));
            members.push_back(id);
            centroids.push_back(centroid);
        }
        const maintain::ClusterHierarchyResult ch =
            maintain::cluster_hierarchy(fresh_tree, members, centroids, opts.resolution, 32, 2);
        CHECK(canonical_shape(tree, new_root) == canonical_shape(fresh_tree, ch.root),
              "the rebuilt region's partition must equal cluster_hierarchy over the "
              "same leaf endpoints (modulo arena ids)",
              "accept");
    }
}

}  // namespace

int main() {
    run_refresh_baselines_medians_and_persistence();
    run_refresh_baselines_empty_and_leaf_only();
    run_due_for_maintenance();
    run_due_for_maintenance_arity();
    run_maintenance_pass_end_to_end();
    run_maintenance_pass_rebuild();
    run_maintenance_pass_refreshes_baselines();
    run_per_node_error_isolation();
    run_corruption_propagates();
    run_trigger_maintain_refresh_then_pass();
    run_maintenance_pass_healthy_tree_untouched();
    run_acceptance_rebuild_partition_matches_build();

    if (g_failures == 0) {
        std::printf("setr-maintain-maintenance-pass-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-maintain-maintenance-pass-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
