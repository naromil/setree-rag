// maintenance_pass tests (slice 4e) — the host-facing pass layer (ADR-0004 §3b,
// ADR-0006 §3): the 30-second calibration-baseline refresh (lower-middle medians
// over internal nodes, persisted via the store), the read-only due_for_maintenance
// probe, the 5-minute run_maintenance_pass cadence with per-node runtime-error
// isolation and a single end-of-pass save, and the trigger_maintain
// refresh-then-pass convenience. The arity-cap cases (slice 4f intent) drive the
// pass over the 8-child arena: due_for_maintenance's arity leg, the deterministic
// step-2 repair, the pre-existing-breach round-trip, and the healthy at-cap
// control.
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
#include <utility>
#include <vector>

#include "tree_rag/core/capability.hpp"
#include "tree_rag/core/embedder.hpp"
#include "tree_rag/core/embedding.hpp"
#include "tree_rag/core/fidelity.hpp"
#include "tree_rag/core/tree.hpp"
#include "tree_rag/core/tree_node.hpp"
#include "tree_rag/core/tree_store.hpp"
#include "tree_rag/maintain/maintenance_pass.hpp"
#include "tree_rag/maintain/target_llm.hpp"
#include "tree_rag/store/sqlite_tree_store.hpp"

namespace core = tree_rag::core;
namespace maintain = tree_rag::maintain;
namespace store = tree_rag::store;

namespace {

int g_failures = 0;
#define CHECK(cond, msg, tag)                                                           \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            ++g_failures;                                                               \
            std::fprintf(stderr, "  FAIL: %s | %s\n", (msg), (tag));                    \
        }                                                                               \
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
constexpr const char* kThrowSentinel = "!!!THROW!!!";

// A scripted TargetLLM: call i returns script[i]; a call past the end of the script
// falls back to the short in-budget default draft "ok" (a test that overshoots the
// intended call count degrades gracefully instead of throwing). A script entry equal
// to kThrowSentinel throws std::runtime_error("simulated transport failure") — the
// per-node error-isolation surface. Every request is copied so the tests can assert
// prompt shape and call order.
class FakeLLM : public maintain::TargetLLM {
   public:
    explicit FakeLLM(std::vector<std::string> script) : script_(std::move(script)) {}

    maintain::ChatResult complete(const maintain::ChatParams& params) const override {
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
    void save_tree(const core::Tree&) override {}
    core::Tree load_tree() const override {
        throw std::runtime_error("NoopTreeStore: load_tree unsupported in this test");
    }
    void save_calibration_baselines(float, float) override {}
    std::pair<float, float> load_calibration_baselines() const override {
        return {1.0F, 1.0F};
    }
};

// A unique temp DB path under the system temp dir; removed on destruction (mirrors
// tests/store/sqlite_tree_store_test.cpp and insert_leaf_test.cpp).
struct TempDb {
    std::filesystem::path path;
    TempDb() {
        const std::string name =
            "tree_rag_maintenance_pass_test_" +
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

bool floats_approx(const std::vector<float>& a, const std::vector<float>& b) {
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

bool emb_approx(const core::Embedding& a, const core::Embedding& b) {
    return floats_approx(a.values, b.values);
}

bool cal_approx(const core::Calibration& a, const core::Calibration& b) {
    return floats_close(a.beta, b.beta) && floats_close(a.tau, b.tau) &&
           floats_close(a.loss_baseline, b.loss_baseline) &&
           floats_close(a.fidelity_baseline, b.fidelity_baseline);
}

std::size_t node_count(const core::Tree& t) {
    std::size_t n = 0;
    while (true) {
        try {
            (void)t.node(static_cast<core::NodeId>(n));
            ++n;
        } catch (const std::out_of_range&) {
            break;
        }
    }
    return n;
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

TreeSnapshot snapshot_tree(const core::Tree& t, std::size_t node_count) {
    TreeSnapshot s;
    s.child_ids.reserve(node_count);
    s.texts.reserve(node_count);
    s.fidelities.reserve(node_count);
    s.losses.reserve(node_count);
    for (std::size_t i = 0; i < node_count; ++i) {
        s.child_ids.push_back(t.node(static_cast<core::NodeId>(i)).child_ids);
        s.texts.push_back(t.node(static_cast<core::NodeId>(i)).text);
        s.fidelities.push_back(t.node(static_cast<core::NodeId>(i)).fidelity);
        s.losses.push_back(t.node(static_cast<core::NodeId>(i)).loss);
    }
    return s;
}

bool snapshot_equal(const TreeSnapshot& a, const TreeSnapshot& b) {
    return a.child_ids == b.child_ids && a.texts == b.texts &&
           a.fidelities == b.fidelities && a.losses == b.losses;
}

// True when every internal node holds at most `cap` children — the ADR-0004 §2b
// branching-factor invariant the arity repair must restore.
bool all_arities_within_cap(const core::Tree& t, std::size_t cap) {
    const std::size_t n = node_count(t);
    for (std::size_t i = 0; i < n; ++i) {
        const core::Node& node = t.node(static_cast<core::NodeId>(i));
        if (!node.is_leaf && node.child_ids.size() > cap) {
            return false;
        }
    }
    return true;
}

// The set of nodes reachable from the root by child_id traversal.
std::vector<bool> reachable_from_root(const core::Tree& t) {
    const std::size_t n = node_count(t);
    std::vector<bool> seen(n, false);
    std::vector<core::NodeId> stack{t.root()};
    while (!stack.empty()) {
        const core::NodeId id = stack.back();
        stack.pop_back();
        const std::size_t idx = static_cast<std::size_t>(id);
        if (idx >= n || seen[idx]) {
            continue;
        }
        seen[idx] = true;
        for (const core::NodeId child : t.node(id).child_ids) {
            stack.push_back(child);
        }
    }
    return seen;
}

// True when exactly `leaf_count` leaf nodes are reachable from the root (the
// arena's only leaves are the input leaves, so this proves every input leaf is
// reachable and no other leaf exists).
bool all_leaves_reachable(const core::Tree& t, std::size_t leaf_count) {
    const std::vector<bool> seen = reachable_from_root(t);
    std::size_t leaves_seen = 0;
    for (std::size_t i = 0; i < seen.size(); ++i) {
        if (seen[i] && t.node(static_cast<core::NodeId>(i)).is_leaf) {
            ++leaves_seen;
        }
    }
    return leaves_seen == leaf_count;
}

// True when every non-root node appears in exactly one parent's child list
// (total child references == node_count - 1): no orphaned, no double-parented
// nodes.
bool no_orphan(const core::Tree& t) {
    const std::size_t n = node_count(t);
    std::size_t total_children = 0;
    for (std::size_t i = 0; i < n; ++i) {
        total_children += t.node(static_cast<core::NodeId>(i)).child_ids.size();
    }
    return total_children == n - 1;
}

// Fail-fast assertions: a call that throws the expected exception type returns true;
// any OTHER exception type propagates (a wrong-type throw is a loud test failure).
bool throws_logic_error(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::logic_error&) {
        return true;
    }
    return false;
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

// G3/G4 arena — the canonical two-internal-children pass tree:
//   P(0, emb {0.6,0.4}) -> C1(1, {0.7,0.3}) -> L1(3, {1,0}), L2(4, {0,1})
//                          C2(2, {0.8,0.2}) -> L3(5, {1,0}), L4(6, {0,1})
// After compute_fidelity_loss:
//   C1 fidelity {-0.2,0.2} (loss 0.283), C2 fidelity {-0.3,0.3} (loss 0.424),
//   P fidelity {-0.1,0.1} (loss 0.495) — all three fire a 0.01/0.01-baseline gate
//   (threshold 0.02), and C1/C2's RC2 floor is 1.5 * median({0,0}) = 0 so their
//   re-summaries always fail (norm >= 0 is never < 0) and escalate restructure.
core::Tree make_pass_tree() {
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.6F, 0.4F});
    t.add_node(std::move(p));

    core::Node c1;
    c1.text = "C1";
    c1.is_leaf = false;
    c1.own_embedding = make_emb({0.7F, 0.3F});
    t.add_node(std::move(c1));
    core::Node c2;
    c2.text = "C2";
    c2.is_leaf = false;
    c2.own_embedding = make_emb({0.8F, 0.2F});
    t.add_node(std::move(c2));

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

    t.node(0).child_ids = {1, 2};
    t.node(1).child_ids = {3, 4};
    t.node(2).child_ids = {5, 6};
    t.set_root(0);
    return t;
}

// G3b arena — the pass tree with C2 and P shifted to zero drift
// (own_embeddings {0.5,0.5}, the leaf centroids):
//   P(0, {0.5,0.5}) -> C1(1, {0.7,0.3}) -> L1(3, {1,0}), L2(4, {0,1})
//                      C2(2, {0.5,0.5}) -> L3(5, {1,0}), L4(6, {0,1})
// After the DP only C1 carries loss 0.283 (gated); C2 is 0/0 and P is 0/0 (loss 0.141
// only because of C1's drift, which C1's successful rewrite then removes) — so a pass
// gates ONLY C1, whose hand-set leaf fidelity {1,0}/{0,1} lifts the RC2 floor to 1.5
// and lets a single in-budget draft succeed (restructure_pending stays false).
core::Tree make_success_tree() {
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.5F, 0.5F});
    t.add_node(std::move(p));

    core::Node c1;
    c1.text = "C1";
    c1.is_leaf = false;
    c1.own_embedding = make_emb({0.7F, 0.3F});
    t.add_node(std::move(c1));
    core::Node c2;
    c2.text = "C2";
    c2.is_leaf = false;
    c2.own_embedding = make_emb({0.5F, 0.5F});
    t.add_node(std::move(c2));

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

    t.node(0).child_ids = {1, 2};
    t.node(1).child_ids = {3, 4};
    t.node(2).child_ids = {5, 6};
    t.set_root(0);
    return t;
}

// G6 arena — a SKEWED pass tree so the fresh medians stay low while one node's loss
// stays high (C1's leaves are added before C2, so C1's children are ids 2,3 and C2
// is id 4):
//   P(0, {0.5,0.5}) -> C1(1, {5.5,0.5}) -> L1(2, {1,0}), L2(3, {0,1})
//                      C2(4, {0.5,0.5}) -> D(5, {0.5,0.5}) -> L3(6, {1,0}), L4(7, {0,1})
// DP result — internal losses {C1: 5.0, C2: 0.0, D: 0.0, P: 2.5}, norms {5.0, 0, 0, 0}:
// the loss median is sorted{0,0,2.5,5.0}[1] = 0 and the fidelity median is 0, so the
// refreshed baselines are (0, 0) and C1 (5.0 > 0) plus P (2.5 > 0) fire the gate —
// while a stale (100, 100) calibration would gate nothing.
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

// G7 arity arena (ported from maintain_subtree_test.cpp's make_arity_tree under a
// new, parameterized name): P(0) with `leaf_count` leaf children (ids 1..leaf_count,
// embeddings {i, 0}), all metrics hand-set healthy (loss 0, fidelity 0). Nothing on
// the arity path reads computed loss/fidelity, so the tree never needs a DP or
// depth pass.
core::Tree make_arity_tree_with_leaves(std::size_t leaf_count) {
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    p.loss = 0.0F;
    p.fidelity = {0.0F, 0.0F};
    t.add_node(std::move(p));

    for (std::size_t i = 1; i <= leaf_count; ++i) {
        core::Node leaf;
        leaf.text = "leaf " + std::to_string(i) + " fact";
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({static_cast<float>(i), 0.0F});
        leaf.loss = 0.0F;
        leaf.fidelity = {0.0F, 0.0F};
        t.add_node(std::move(leaf));
    }

    std::vector<core::NodeId> children;
    children.reserve(leaf_count);
    for (std::size_t i = 1; i <= leaf_count; ++i) {
        children.push_back(static_cast<core::NodeId>(i));
    }
    t.node(0).child_ids = std::move(children);
    t.set_root(0);
    return t;
}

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
    const std::size_t child_counts[3] = {8, 8, 7};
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
        CHECK(floats_close(out.beta, 0.7F) && floats_close(out.tau, 0.9F),
              "beta/tau must survive the refresh untouched", "g1a");
        const auto stored = store.load_calibration_baselines();
        CHECK(floats_close(stored.first, 2.0F) && floats_close(stored.second, 1.5F),
              "the refresh must persist (2.0, 1.5) to the store", "g1a");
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
        CHECK(floats_close(out.beta, 0.7F) && floats_close(out.tau, 0.9F),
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
            CHECK(cal_approx(out, in),
                  "empty tree: cal must be returned unchanged", "g1c");
            const auto stored = store.load_calibration_baselines();
            CHECK(floats_close(stored.first, 1.0F) &&
                      floats_close(stored.second, 1.0F),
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
            CHECK(pr.nodes_processed == 0 && pr.flattened == 0 && pr.regrouped == 0 &&
                      pr.deferred == 0 && pr.truncated == 0 && pr.errors == 0 &&
                      !pr.restructure_pending,
                  "empty tree: the pass must return an empty result", "g1c");
            CHECK(llm.call_count() == 0,
                  "empty tree: the pass must never call the LLM", "g1c");
        }
        {
            // Reopen the same db with a fresh connection (the writer closed above):
            // the empty pass persisted an EMPTY set, which load_tree reports loudly.
            store::SqliteTreeStore reader(db.path);
            bool threw = false;
            try {
                (void)reader.load_tree();
            } catch (const std::runtime_error&) {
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
        CHECK(cal_approx(out, in),
              "leaf-only tree: no internal nodes -> cal returned unchanged", "g1d");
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

        const std::vector<core::NodeId> due =
            maintain::due_for_maintenance(tree, cal, opts);

        CHECK(due == std::vector<core::NodeId>({1, 4}),
              "the two gate-passing internals must be returned in ASCENDING NodeId "
              "order",
              "g2");
        CHECK(due.size() == 2, "exactly two nodes due", "g2");
        for (const core::NodeId id : due) {
            CHECK(!tree.node(id).is_leaf,
                  "leaves must never be due for maintenance", "g2");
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
// G2b — due_for_maintenance arity leg (ADR-0004 §2b): an internal node holding more
// than the cap is ALWAYS due, even with healthy metrics; a node at exactly the cap
// is not; the result stays in ascending NodeId order even when the DFS collect
// order differs.
// -----------------------------------------------------------------------------------
void run_due_for_maintenance_arity() {
    core::Tree tree = make_arity_due_tree();
    const core::Calibration cal;    // loss_baseline 1, fidelity_baseline 1
    const maintain::MaintainOptions opts;  // lambda_loss 2, lambda_fid 2, arity_cap 7
    const TreeSnapshot before = snapshot_tree(tree, node_count(tree));

    const std::vector<core::NodeId> due =
        maintain::due_for_maintenance(tree, cal, opts);

    // The equality pins membership AND order: exactly the two 8-child internals
    // (ids 1 and 2) in ASCENDING NodeId order — the DFS collect order was {2, 1} —
    // and the 7-child node 3 (at exactly the cap) is absent.
    CHECK(due == std::vector<core::NodeId>({1, 2}),
          "the two 8-child internals must be due, in ascending NodeId order",
          "arity-due");
    CHECK(due.size() == 2, "exactly the two over-cap internals are due", "arity-due");
    for (const core::NodeId id : due) {
        CHECK(tree.node(id).child_ids.size() == 8,
              "each due node must be one of the 8-child internals", "arity-due");
        CHECK(!tree.node(id).is_leaf, "leaves are never due", "arity-due");
    }
    CHECK(snapshot_equal(before, snapshot_tree(tree, node_count(tree))),
          "due_for_maintenance must be read-only: the arena is untouched",
          "arity-due");
}

// -----------------------------------------------------------------------------------
// G3 — run_maintenance_pass end-to-end + persistence
// -----------------------------------------------------------------------------------

void run_maintenance_pass_end_to_end() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        core::Tree tree = make_pass_tree();
        core::compute_fidelity_loss(tree, 2);
        core::compute_subtree_depths(tree);
        FakeEmbedder emb(2);
        // RC2 drafts stay in budget (M = 2 tokens per internal, drafts are 1 token),
        // so each summarize attempt is a SINGLE call and never hits the E4 path.
        emb.overrides["bad1"] = {0.7F, 0.3F};
        emb.overrides["bad2"] = {0.7F, 0.3F};
        emb.overrides["bad3"] = {0.8F, 0.2F};
        emb.overrides["bad4"] = {0.8F, 0.2F};
        // C1 consumes 2 drafts, C2 consumes 2 drafts; P is then driven by its
        // flagged children and its step-3 regroup of flagged C1 needs ONE valid
        // cluster response (which short-circuits: one group holds all of S).
        FakeLLM llm({"bad1", "bad2", "bad3", "bad4", "Group 1: 3; 4"});
        const core::Calibration cal{1.0F, 1.0F, 0.01F, 0.01F};
        const maintain::MaintainOptions opts;

        const maintain::MaintainPassResult res = maintain::run_maintenance_pass(
            tree, emb, llm, store, cal, opts);

        // C1 and C2 both fire the gate and both FAIL their RC2 floor (leaf children
        // -> floor 0 -> the post-rewrite ||fidelity|| >= 0 is never strictly below
        // 0), so both are flagged; P is processed because a flagged child must not
        // be skipped — the pass counts all three (the spec's "2" overlooked the
        // flagged-child propagation; the header documents it: "a node whose result
        // carries restructure_needed is inserted so its parent regroups it on this
        // same pass").
        CHECK(res.nodes_processed == 3,
              "C1 + C2 gated, P driven by its flagged children", "g3a");
        // Short in-budget drafts never hard-truncate: the RC2 failures come from the
        // fidelity-floor leg, not from E4 truncation, so the pass-level truncated
        // count is 0 (and the persisted texts equal the drafts verbatim).
        CHECK(res.truncated == 0,
              "in-budget drafts: no E4 truncation anywhere in the pass", "g3a");
        CHECK(res.restructure_pending,
              "C1's and C2's restructure escalation must set the pass flag", "g3a");
        CHECK(res.flattened == 0 && res.regrouped == 0 && res.deferred == 0 &&
                  res.errors == 0,
              "no structural action, no deferral, no errors", "g3a");
        CHECK(llm.call_count() == 5 && llm.remaining() == 0,
              "the script must be consumed exactly (2 + 2 + 1 calls)", "g3a");

        CHECK(tree.node(1).text == "bad2",
              "C1's final summary is its second RC2 draft", "g3a");
        CHECK(tree.node(2).text == "bad4",
              "C2's final summary is its second RC2 draft", "g3a");
        CHECK(tree.node(0).text == "P",
              "P's step-3 regroup of flagged C1 short-circuits (one group holds "
              "all of S): P is untouched",
              "g3a");
        CHECK(emb_approx(tree.node(1).own_embedding, make_emb({0.7F, 0.3F})) &&
                  emb_approx(tree.node(2).own_embedding, make_emb({0.8F, 0.2F})),
              "the accepted drafts must be re-embedded into the arena", "g3a");
    }

    // Reopen the same db with a fresh connection: the pass's single end-of-pass
    // save must have persisted the partial progress.
    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(!loaded.empty() && node_count(loaded) == 7,
          "reloaded tree must be the full 7-node arena", "g3a");
    CHECK(loaded.node(1).text == "bad2" && loaded.node(2).text == "bad4",
          "the RC2 drafts must round-trip through the store", "g3a");
    CHECK(loaded.node(0).text == "P",
          "P's untouched text must round-trip too", "g3a");
    CHECK(floats_approx(loaded.node(1).fidelity, {-0.2F, 0.2F}) &&
              floats_approx(loaded.node(2).fidelity, {-0.3F, 0.3F}),
          "the post-pass DP state must round-trip", "g3a");

    // The reloaded arena must stay DP-valid (the whole-tree recompute must not
    // throw over it).
    core::Tree mutable_loaded = loaded;
    core::compute_fidelity_loss(mutable_loaded, 2);
    CHECK(true, "compute_fidelity_loss over the reloaded tree must not throw",
          "g3a");

    // (b) Success path: hand-set C1's children fidelity {1,0}/{0,1} lifts C1's RC2
    // floor to 1.5; a single in-budget draft at the leaf centroid rewrites C1 with
    // zero residual drift and succeeds on the FIRST attempt. C2 and P sit at zero
    // drift, so after C1's success nothing else is gated — the pass ends with no
    // restructure pending at all.
    {
        core::Tree tree = make_success_tree();
        core::compute_fidelity_loss(tree, 2);
        core::compute_subtree_depths(tree);
        tree.node(3).fidelity = {1.0F, 0.0F};  // L1 — the RC2 floor source
        tree.node(4).fidelity = {0.0F, 1.0F};  // L2
        FakeEmbedder emb(2);
        emb.overrides["good"] = {0.5F, 0.5F};
        FakeLLM llm({"good"});
        NoopTreeStore store;
        const core::Calibration cal{1.0F, 1.0F, 0.01F, 0.01F};

        const maintain::MaintainPassResult res = maintain::run_maintenance_pass(
            tree, emb, llm, store, cal, maintain::MaintainOptions{});

        CHECK(res.nodes_processed == 1,
              "only C1 is gated (C2 and P have zero drift after the rewrite)", "g3b");
        CHECK(llm.call_count() == 1,
              "one in-budget draft must succeed on the first RC2 attempt", "g3b");
        CHECK(tree.node(1).text == "good",
              "C1's summary must be the successful draft", "g3b");
        CHECK(res.truncated == 0,
              "the success path must never hit E4 truncation", "g3b");
        CHECK(!res.restructure_pending,
              "all processed nodes succeeded: nothing restructure-pending", "g3b");
        CHECK(res.flattened == 0 && res.regrouped == 0 && res.deferred == 0 &&
                  res.errors == 0,
              "the success path must take no other action", "g3b");
        CHECK(floats_approx(tree.node(1).fidelity, {0.0F, 0.0F}),
              "C1's rewrite at the leaf centroid must leave zero drift", "g3b");
    }
}

// -----------------------------------------------------------------------------------
// G4 — per-node error isolation: a mid-pass transport failure is caught, counted,
// and does not touch or flag the failed node; the rest of the pass completes.
// -----------------------------------------------------------------------------------

void run_per_node_error_isolation() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        core::Tree tree = make_pass_tree();
        core::compute_fidelity_loss(tree, 2);
        core::compute_subtree_depths(tree);
        FakeEmbedder emb(2);
        emb.overrides["bad1"] = {0.7F, 0.3F};
        emb.overrides["bad2"] = {0.7F, 0.3F};
        // Post-order visits C1 (id 1) before C2 (id 2): C1 consumes its two drafts,
        // C2's FIRST call is the transport-failure sentinel, and the trailing two
        // entries are what P's step-3 cluster retry consumes (both malformed ->
        // the regroup defers).
        FakeLLM llm({"bad1", "bad2", "!!!THROW!!!", "bad3", "bad4"});
        const core::Calibration cal{1.0F, 1.0F, 0.01F, 0.01F};
        const maintain::MaintainOptions opts;

        const maintain::MaintainPassResult res = maintain::run_maintenance_pass(
            tree, emb, llm, store, cal, opts);

        CHECK(res.errors == 1,
              "exactly the sentinel node's runtime_error must be caught", "g4");
        CHECK(res.nodes_processed == 3,
              "C1 + C2 processed, P driven by flagged C1 (the erroring C2 is never "
              "flagged)",
              "g4");
        CHECK(res.restructure_pending,
              "C1's completed restructure must set the pass flag", "g4");
        CHECK(res.deferred == 1,
              "P's regroup of flagged C1 defers: both cluster retries are malformed",
              "g4");
        CHECK(res.flattened == 0 && res.regrouped == 0 && res.truncated == 0,
              "no other action in the pass", "g4");
        CHECK(llm.call_count() == 5 && llm.remaining() == 0,
              "the sentinel call counts like any other", "g4");
        CHECK(llm.requests().size() == 5,
              "the sentinel request must be recorded like any other", "g4");

        CHECK(tree.node(1).text == "bad2",
              "the non-throwing node's RC2 completed: its second draft is stored",
              "g4");
        CHECK(tree.node(2).text == "C2",
              "the erroring node must be untouched (summarize fails before any "
              "mutation)",
              "g4");
        CHECK(tree.node(0).text == "P",
              "P's deferred regroup must leave P untouched too", "g4");
    }

    // The end-of-pass save persists partial progress: the completed node's draft,
    // the erroring node's original text.
    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(!loaded.empty(), "the pass must persist even with an isolated error",
          "g4");
    CHECK(loaded.node(1).text == "bad2" && loaded.node(2).text == "C2",
          "partial progress must round-trip (draft saved, erroring node unchanged)",
          "g4");
}

// -----------------------------------------------------------------------------------
// G5 — corruption propagates: a std::logic_error (maintain_subtree's childless-
// internal guard) is NOT caught by the pass — a corrupted arena fails loudly.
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
    CHECK(threw,
          "a childless internal must throw std::logic_error THROUGH the pass",
          "g5");
    CHECK(llm.call_count() == 0,
          "the maintain_subtree guard must fire before any LLM call", "g5");
    CHECK(tree.node(1).text == "orphan",
          "a rejected pass must not mutate the tree", "g5");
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
        FakeLLM llm({"bad1", "bad2", "Group 1: 2; 3"});
        const core::Calibration stale{0.7F, 0.9F, 100.0F, 100.0F};

        const maintain::MaintainPassResult res = maintain::trigger_maintain(
            tree, emb, llm, store, stale, maintain::MaintainOptions{});

        // The refreshed medians: losses {0, 0, 2.5, 5.0} -> lower-middle 0;
        // norms {0, 0, 0, 5.0} -> 0. Under the stale 100/100 calibration nothing
        // would fire; under (0, 0) C1 (loss 5.0) and P (loss 2.5) are gated.
        const auto stored = store.load_calibration_baselines();
        CHECK(!(floats_close(stored.first, 100.0F) &&
                floats_close(stored.second, 100.0F)),
              "the stale baselines must be overwritten by the refresh", "g6");
        CHECK(floats_close(stored.first, 0.0F) &&
                  floats_close(stored.second, 0.0F),
              "the store must hold the fresh medians (0, 0)", "g6");

        CHECK(res.nodes_processed == 2,
              "the pass must run on the FRESH calibration: C1 and P fire the gate",
              "g6");
        CHECK(res.restructure_pending,
              "C1's RC2 floor is 0 (leaf children): both attempts fail", "g6");
        CHECK(res.errors == 0 && res.deferred == 0 && res.truncated == 0,
              "no failures on the refresh-then-pass path", "g6");
        CHECK(llm.call_count() == 3 && llm.remaining() == 0,
              "C1 consumes 2 drafts, P's flagged-child regroup consumes 1 cluster "
              "call",
              "g6");
        CHECK(tree.node(1).text == "bad2",
              "C1's rewritten summary must be persisted by the pass", "g6");
        CHECK(tree.node(0).text == "P",
              "P's regroup of flagged C1 short-circuits: P untouched", "g6");
    }

    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(!loaded.empty() && node_count(loaded) == 8,
          "the pass result must be persisted (8-node arena)", "g6");
    CHECK(loaded.node(1).text == "bad2",
          "the persisted tree must carry C1's new summary", "g6");
}

// -----------------------------------------------------------------------------------
// G7 — arity-cap repair through the pass layer (slice 4f intent): the arity leg of
// the gate fires on an 8-child node even with healthy metrics, and
// run_maintenance_pass repairs it via maintain_subtree's deterministic step-2
// regroup — one new group node materialized under P, then both summarized
// bottom-up — and persists the repaired shape exactly once at the end.
// -----------------------------------------------------------------------------------

void run_maintenance_pass_repairs_arity() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        core::Tree tree = make_arity_tree_with_leaves(8);
        FakeEmbedder emb(2);
        // Step 2 materializes ONE new group node (id 9) and summarizes bottom-up:
        // the group node first, then P — two in-budget draft calls total.
        FakeLLM llm({"d9", "dP"});
        // Baselines 1/1 with lambda 2: the metrics are healthy (0 loss, 0
        // fidelity) — ONLY the arity leg can fire the gate.
        const core::Calibration cal;
        const maintain::MaintainOptions opts;

        const maintain::MaintainPassResult res = maintain::run_maintenance_pass(
            tree, emb, llm, store, cal, opts);

        CHECK(res.nodes_processed == 1,
              "exactly the gated 8-child node must be processed (leaves never)",
              "arity-pass");
        CHECK(res.regrouped == 1,
              "the arity breach must materialize exactly one deterministic regroup",
              "arity-pass");
        CHECK(res.errors == 0,
              "no runtime failures in the repair pass", "arity-pass");
        CHECK(!res.restructure_pending,
              "a successful regroup must not escalate restructure", "arity-pass");
        CHECK(res.flattened == 0 && res.deferred == 0 && res.truncated == 0,
              "no other structural action may fire alongside the regroup",
              "arity-pass");
        CHECK(llm.call_count() == 2 && llm.remaining() == 0,
              "the script must be consumed exactly (group node, then P)",
              "arity-pass");

        // The repaired shape, pinned from maintain_subtree_test's run_g3: the 8
        // collinear leaves cluster into {1,3,4,5,6,7,8} (the bisection peels {2}
        // off) plus the singleton {2} — P ends at arity 2 with the new group node
        // 9 first, then the singleton.
        CHECK(tree.node(0).child_ids == std::vector<core::NodeId>({9, 2}),
              "P must hold the new group node then the singleton (arity 2)",
              "arity-pass");
        CHECK(tree.node(9).child_ids ==
                  std::vector<core::NodeId>({1, 3, 4, 5, 6, 7, 8}),
              "the group node must fold the 7-member group", "arity-pass");
        CHECK(tree.node(9).text == "d9" && tree.node(0).text == "dP",
              "both step-2 drafts must land in the arena", "arity-pass");
        CHECK(node_count(tree) == 10,
              "8 leaves + group 9 + root = 10 nodes", "arity-pass");
        CHECK(all_arities_within_cap(tree, 7),
              "every internal node must hold at most 7 children after the repair",
              "arity-pass");
        CHECK(all_leaves_reachable(tree, 8),
              "all eight leaves must be reachable from the root", "arity-pass");
        CHECK(no_orphan(tree),
              "no node may be orphaned or double-parented", "arity-pass");
    }

    // Fresh connection: the pass's single end-of-pass save must have persisted the
    // repaired shape.
    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(node_count(loaded) == 10,
          "the repaired arena must reload in full (10 nodes)", "arity-pass");
    CHECK(loaded.node(0).child_ids == std::vector<core::NodeId>({9, 2}),
          "P's repaired arity must persist", "arity-pass");
    CHECK(loaded.node(9).child_ids ==
              std::vector<core::NodeId>({1, 3, 4, 5, 6, 7, 8}),
          "the group node's folded children must persist", "arity-pass");
    CHECK(loaded.node(9).text == "d9" && loaded.node(0).text == "dP",
          "the step-2 drafts must round-trip through the store", "arity-pass");
    CHECK(all_arities_within_cap(loaded, 7) && all_leaves_reachable(loaded, 8) &&
              no_orphan(loaded),
          "the persisted shape must respect the cap with every leaf reachable",
          "arity-pass");
}

// The pre-existing-breach variant: the 8-child arena is saved to disk and the
// store is CLOSED before the pass runs — a DB produced before the arity repair
// landed. A fresh store over the same file loads the breached arena; the pass
// repairs it in place and persists the repaired shape over the breach.
void run_maintenance_pass_repairs_pre_existing_breach() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        core::Tree tree = make_arity_tree_with_leaves(8);
        store.save_tree(tree);
    }

    {
        // A fresh connection over the same file — the pre-existing breach.
        store::SqliteTreeStore store(db.path);
        core::Tree tree = store.load_tree();
        FakeEmbedder emb(2);
        FakeLLM llm({"d9", "dP"});
        const core::Calibration cal;
        const maintain::MaintainOptions opts;

        const maintain::MaintainPassResult res = maintain::run_maintenance_pass(
            tree, emb, llm, store, cal, opts);

        CHECK(res.nodes_processed == 1 && res.regrouped == 1,
              "the reloaded 8-child node must be processed and regrouped",
              "arity-pre");
        CHECK(res.errors == 0 && !res.restructure_pending,
              "the pre-existing breach must repair cleanly", "arity-pre");
        CHECK(tree.node(0).child_ids == std::vector<core::NodeId>({9, 2}),
              "the reloaded P must hold the group node then the singleton",
              "arity-pre");
        CHECK(node_count(tree) == 10,
              "8 leaves + group 9 + root = 10 nodes", "arity-pre");
        CHECK(all_arities_within_cap(tree, 7),
              "the in-memory repair must bring every internal node under the cap",
              "arity-pre");
    }

    {
        // Fresh connection once more: the pass's end-of-pass save must have
        // persisted the repaired shape OVER the breached one.
        store::SqliteTreeStore reader(db.path);
        const core::Tree loaded = reader.load_tree();
        CHECK(node_count(loaded) == 10,
              "the repaired arena must reload in full (10 nodes)", "arity-pre");
        CHECK(loaded.node(0).child_ids == std::vector<core::NodeId>({9, 2}),
              "P's repaired arity must persist over the pre-existing breach",
              "arity-pre");
        CHECK(loaded.node(9).child_ids ==
                  std::vector<core::NodeId>({1, 3, 4, 5, 6, 7, 8}),
              "the group node's fold must persist", "arity-pre");
        CHECK(all_arities_within_cap(loaded, 7) && all_leaves_reachable(loaded, 8) &&
                  no_orphan(loaded),
              "the persisted shape must be repaired, capped, and complete",
              "arity-pre");
    }
}

// The healthy-tree control: a 7-child arena (exactly at the cap, healthy metrics)
// fires nothing — the pass walks it, processes zero nodes, never calls the LLM,
// and leaves the arena byte-for-byte identical.
void run_maintenance_pass_healthy_tree_untouched() {
    core::Tree tree = make_arity_tree_with_leaves(7);
    FakeEmbedder emb(2);
    FakeLLM llm({});
    NoopTreeStore store;
    const core::Calibration cal;
    const maintain::MaintainOptions opts;
    const TreeSnapshot before = snapshot_tree(tree, node_count(tree));

    const maintain::MaintainPassResult res = maintain::run_maintenance_pass(
        tree, emb, llm, store, cal, opts);

    CHECK(res.nodes_processed == 0,
          "a healthy at-cap tree: nothing fires the gate (7 not > 7, metrics 0)",
          "arity-healthy");
    CHECK(res.regrouped == 0 && res.flattened == 0 && res.deferred == 0 &&
              res.truncated == 0 && res.errors == 0 && !res.restructure_pending,
          "a healthy tree must produce an all-zero pass result", "arity-healthy");
    CHECK(llm.call_count() == 0,
          "a healthy tree must never call the LLM", "arity-healthy");
    CHECK(snapshot_equal(before, snapshot_tree(tree, node_count(tree))),
          "a healthy tree must pass through untouched", "arity-healthy");
}

}  // namespace

int main() {
    run_refresh_baselines_medians_and_persistence();
    run_refresh_baselines_empty_and_leaf_only();
    run_due_for_maintenance();
    run_due_for_maintenance_arity();
    run_maintenance_pass_end_to_end();
    run_per_node_error_isolation();
    run_corruption_propagates();
    run_trigger_maintain_refresh_then_pass();
    run_maintenance_pass_repairs_arity();
    run_maintenance_pass_repairs_pre_existing_breach();
    run_maintenance_pass_healthy_tree_untouched();

    if (g_failures == 0) {
        std::printf("tree-rag-maintain-maintenance-pass-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "tree-rag-maintain-maintenance-pass-test: %d CHECK(S) FAILED\n",
                 g_failures);
    return EXIT_FAILURE;
}
