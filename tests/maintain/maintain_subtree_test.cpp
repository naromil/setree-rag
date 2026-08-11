// maintain_subtree tests (slice 4d, PART 1) — the RC4 maintainer state machine
// (ADR-0005 §4, ADR-0006 §3): the needs_maintenance gate, the depth-anomaly flatten
// (step 1), the arity regroup (step 2), the RC2 re-summarize floor (step 4), and
// the fail-fast guards. Step 3 (regroup) and maintenance_sweep are PART 2 (groups
// G4/G4b/G4c/G4d/G4e/G6) and append to this same file.
//
// Zero-dependency assert harness (mirrors tests/maintain/summarize_subtree_test.cpp
// and insert_leaf_test.cpp): CHECK macro + main returning failure. A FakeEmbedder
// (map overrides + deterministic FNV-1a hash-seeded fallback) and a scripted
// FakeLLM (in-order responses, short "ok" default when the script is exhausted,
// copies of every request's messages) stand in for the embedder/LLM. Fixtures are
// DP-consistent arenas; fidelity/loss are hand-set ONLY where the machine reads
// stored values BEFORE its first summarize (the step-4 floor reads stored children
// fidelity), because every summarize ends with a whole-tree recompute that
// overwrites them — post-call assertions verify DP mechanics, never hand-set values.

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
#include <unordered_set>
#include <utility>
#include <vector>

#include "tree_rag/core/capability.hpp"
#include "tree_rag/core/embedder.hpp"
#include "tree_rag/core/embedding.hpp"
#include "tree_rag/core/fidelity.hpp"
#include "tree_rag/core/tree.hpp"
#include "tree_rag/core/tree_node.hpp"
#include "tree_rag/maintain/maintain_subtree.hpp"
#include "tree_rag/maintain/target_llm.hpp"

namespace core = tree_rag::core;
namespace maintain = tree_rag::maintain;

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

// A scripted TargetLLM: call i returns script[i] when one remains, otherwise the
// short in-budget default draft "ok" (a test that overshoots the intended script
// degrades gracefully instead of throwing). Every request's messages are copied so
// the tests can assert prompt shape and call ORDER.
class FakeLLM : public maintain::TargetLLM {
   public:
    explicit FakeLLM(std::vector<std::string> script) : script_(std::move(script)) {}

    maintain::ChatResult complete(const maintain::ChatParams& params) const override {
        std::lock_guard<std::mutex> lock(requests_mutex_);
        requests_.push_back(params);
        const std::size_t i = call_count_++;
        maintain::ChatResult result;
        result.content = (i < script_.size()) ? script_[i] : std::string("ok");
        return result;
    }

    std::size_t call_count() const { return call_count_.load(); }

    // Copies of every request's messages, in call order (by value — the double
    // outlives the assertions, so a copy is the safe surface).
    std::vector<std::vector<maintain::ChatMessage>> requests() const {
        std::lock_guard<std::mutex> lock(requests_mutex_);
        std::vector<std::vector<maintain::ChatMessage>> copies;
        copies.reserve(requests_.size());
        for (const maintain::ChatParams& params : requests_) {
            copies.push_back(params.messages);
        }
        return copies;
    }

    std::size_t remaining() const {
        return (call_count_ < script_.size()) ? script_.size() - call_count_ : 0;
    }

   private:
    std::vector<std::string> script_;
    mutable std::atomic<std::size_t> call_count_{0};
    mutable std::vector<maintain::ChatParams> requests_;
    mutable std::mutex requests_mutex_;
};

// -----------------------------------------------------------------------------------
// Harness helpers
// -----------------------------------------------------------------------------------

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

bool contains(const std::string& haystack, std::string_view needle) {
    return haystack.find(needle) != std::string::npos;
}

float norm2(const std::vector<float>& v) {
    float acc = 0.0F;
    for (const float x : v) {
        acc += x * x;
    }
    return std::sqrt(acc);
}

// Fail-fast assertions: a call that throws the expected exception type returns true;
// any OTHER exception type propagates (a wrong-type throw is a loud test failure).
// std::out_of_range derives from std::logic_error, so the two helpers must be
// distinct — throws_out_of_range proves the specific subclass, not just logic_error.
bool throws_logic_error(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::logic_error&) {
        return true;
    }
    return false;
}

bool throws_out_of_range(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::out_of_range&) {
        return true;
    }
    return false;
}

bool all_flags_false(const maintain::MaintainResult& r) {
    return !r.flattened && !r.regrouped && !r.truncated && !r.deferred &&
           !r.restructure_needed;
}

// A full-shape snapshot of a flat arena — every node's child set and text — used by
// the "tree unchanged" assertions: the deferred, failure, and short-circuit paths
// must leave the arena byte-for-byte identical (no node may be added, re-parented,
// or re-summarized).
struct TreeSnapshot {
    std::vector<std::vector<core::NodeId>> child_ids;
    std::vector<std::string> texts;
};

TreeSnapshot snapshot_tree(const core::Tree& t, std::size_t node_count) {
    TreeSnapshot s;
    s.child_ids.reserve(node_count);
    s.texts.reserve(node_count);
    for (std::size_t i = 0; i < node_count; ++i) {
        s.child_ids.push_back(t.node(static_cast<core::NodeId>(i)).child_ids);
        s.texts.push_back(t.node(static_cast<core::NodeId>(i)).text);
    }
    return s;
}

bool snapshot_equal(const TreeSnapshot& a, const TreeSnapshot& b) {
    return a.child_ids == b.child_ids && a.texts == b.texts;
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

// True when every input leaf (arena ids 0..leaf_count-1) appears in exactly one
// parent's child list — a PER-LEAF reference count, so a missing or
// double-parented leaf fails the check even if the aggregate count balances out.
bool leaves_covered_exactly_once(const core::Tree& t, std::size_t leaf_count) {
    const std::size_t n = node_count(t);
    std::vector<std::size_t> references(leaf_count, 0);
    for (std::size_t i = 0; i < n; ++i) {
        for (const core::NodeId child : t.node(static_cast<core::NodeId>(i)).child_ids) {
            const std::size_t idx = static_cast<std::size_t>(child);
            if (idx < leaf_count) {
                ++references[idx];
            }
        }
    }
    for (const std::size_t count : references) {
        if (count != 1) {
            return false;
        }
    }
    return true;
}

// -----------------------------------------------------------------------------------
// Test fixtures
// -----------------------------------------------------------------------------------

// G2 flatten arena: P(0) -> C1(1, leaf), C2(2); C2 -> G(3) -> L(4, leaf) plus
// X(5, leaf). The breacher C2 needs TWO children for the flatten to be legal — the
// machine's "flatten impossible" rule (a promotion of an only child would strand C2
// as a childless internal) is what G2b exercises — so X is C2's second child and the
// deepest grandchild G* = G(3). After compute_subtree_depths: L=0, G=1, X=0, C1=0,
// C2=2; median{P's children depths} = median{0,2} = 0, so C2 breaches (2 > 0+1).
core::Tree make_flatten_tree() {
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(p));

    core::Node c1;
    c1.text = "c1 leaf fact";
    c1.is_leaf = true;
    c1.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(c1));

    core::Node c2;
    c2.text = "C2 summary";
    c2.is_leaf = false;
    c2.own_embedding = make_emb({0.0F, 1.0F});
    t.add_node(std::move(c2));

    core::Node g;
    g.text = "G summary";
    g.is_leaf = false;
    g.own_embedding = make_emb({2.0F, 0.0F});
    t.add_node(std::move(g));

    core::Node l;
    l.text = "L fact leaf";
    l.is_leaf = true;
    l.own_embedding = make_emb({2.0F, 0.0F});
    t.add_node(std::move(l));

    core::Node x;
    x.text = "x fact leaf child";
    x.is_leaf = true;
    x.own_embedding = make_emb({0.0F, 1.0F});
    t.add_node(std::move(x));

    t.node(0).child_ids = {1, 2};
    t.node(2).child_ids = {3, 5};
    t.node(3).child_ids = {4};

    t.set_root(0);
    return t;
}

// G2b flatten-skip arena: P(0) -> C2(1) -> G(2, leaf) plus C1(3, leaf). C2 has
// exactly ONE child. Depths: G=0, C2=1, C1=0; median{P's children depths} =
// median{0,1} = 0, so with delta = 0 C2 breaches (1 > 0) but the flatten is
// impossible (< 2 children) — the machine falls through to RC2. C2's embedding
// equals G's, so the DP leaves C2 at zero fidelity/loss and RC3 finds no anomalous
// child: the flow reaches step 4 with floor = 1.5 × median(0, 0) = 0.
core::Tree make_skip_flatten_tree() {
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(p));

    core::Node c2;
    c2.text = "C2 summary";
    c2.is_leaf = false;
    c2.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(c2));

    core::Node g;
    g.text = "g fact gamma";
    g.is_leaf = true;
    g.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(g));

    core::Node c1;
    c1.text = "c1 leaf fact";
    c1.is_leaf = true;
    c1.own_embedding = make_emb({0.0F, 1.0F});
    t.add_node(std::move(c1));

    t.node(0).child_ids = {3, 1};
    t.node(1).child_ids = {2};

    t.set_root(0);
    return t;
}

// G3 arity arena: P(0) with EIGHT leaf children (1..8) — an arity breach (step 2,
// > 7 children) fires the deterministic regroup (this fixture feeds
// run_g3_arity_regrouped). Nothing reads fidelity/loss on this path, so they are
// hand-set to zero per the group recipe and the tree never needs a DP or depth
// pass (leaf depths default to 0 — no anomaly).
core::Tree make_arity_tree() {
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    p.loss = 0.0F;
    p.fidelity = {0.0F, 0.0F};
    t.add_node(std::move(p));

    for (std::size_t i = 1; i <= 8; ++i) {
        core::Node leaf;
        leaf.text = "leaf " + std::to_string(i) + " fact";
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({static_cast<float>(i), 0.0F});
        leaf.loss = 0.0F;
        leaf.fidelity = {0.0F, 0.0F};
        t.add_node(std::move(leaf));
    }

    t.node(0).child_ids = {1, 2, 3, 4, 5, 6, 7, 8};

    t.set_root(0);
    return t;
}

// G5 RC2 arena: P(0) with two leaf children a(1, emb {1,0}) and b(2, emb {0,1}).
// The children's stored fidelity is hand-set by each test BEFORE the call — the
// step-4 floor reads it (1.5 × median of the children's norms) before any
// summarize; every summarize ends with a whole-tree DP that overwrites hand-set
// values, so post-call assertions only check DP mechanics. M (children token
// budget) = estimate("a fact alpha") + estimate("b fact beta") = 3 + 2 = 5.
core::Tree make_rc2_tree() {
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(p));

    core::Node a;
    a.text = "a fact alpha";
    a.is_leaf = true;
    a.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(a));

    core::Node b;
    b.text = "b fact beta";
    b.is_leaf = true;
    b.own_embedding = make_emb({0.0F, 1.0F});
    t.add_node(std::move(b));

    t.node(0).child_ids = {1, 2};

    t.set_root(0);
    return t;
}

// G4/G4b regroup arena: P(0) -> C1(1, internal), C2(2, internal), C3(3, internal);
// C2 -> a(4), b(5), c(6) with the explicit 2-dim embeddings [1,0], [0,1], [0.7,0.7];
// C1 -> c1a(7); C3 -> c3a(8). Each test hand-sets the stored child losses AFTER the
// canonical DP — the step-3 gate (3 × median loss, or a flagged child) reads them
// BEFORE any summarize, and every summarize ends with a whole-tree recompute that
// overwrites hand-set values (post-call assertions verify DP mechanics, never the
// hand-set triggers).
core::Tree make_g4_tree() {
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(p));

    core::Node c1;
    c1.text = "c1 summary fixture";
    c1.is_leaf = false;
    c1.own_embedding = make_emb({1.0F, 1.0F});
    t.add_node(std::move(c1));

    core::Node c2;
    c2.text = "C2 summary fixture";
    c2.is_leaf = false;
    c2.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(c2));

    core::Node c3;
    c3.text = "c3 summary fixture";
    c3.is_leaf = false;
    c3.own_embedding = make_emb({-1.0F, 1.0F});
    t.add_node(std::move(c3));

    core::Node a;
    a.text = "a fact alpha";
    a.is_leaf = true;
    a.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(a));

    core::Node b;
    b.text = "b fact beta";
    b.is_leaf = true;
    b.own_embedding = make_emb({0.0F, 1.0F});
    t.add_node(std::move(b));

    core::Node c;
    c.text = "c fact gamma";
    c.is_leaf = true;
    c.own_embedding = make_emb({0.7F, 0.7F});
    t.add_node(std::move(c));

    core::Node c1a;
    c1a.text = "c1 fact alpha";
    c1a.is_leaf = true;
    c1a.own_embedding = make_emb({0.5F, 0.5F});
    t.add_node(std::move(c1a));

    core::Node c3a;
    c3a.text = "c3 fact alpha";
    c3a.is_leaf = true;
    c3a.own_embedding = make_emb({-0.5F, -0.5F});
    t.add_node(std::move(c3a));

    t.node(0).child_ids = {1, 2, 3};
    t.node(1).child_ids = {7};
    t.node(2).child_ids = {4, 5, 6};
    t.node(3).child_ids = {8};

    t.set_root(0);
    return t;
}

// G4c k_min arena: P(0) -> C1(1), C2(2), C3(3); C2 has FIVE leaf children
// (ids 4..8) instead of make_g4_tree's three — the smallest set that routes the
// step-3 regroup to the deterministic Leiden regroup (|S| ≥ k_min = 5). C1/C3
// keep their own leaves at 9/10 (renumbered so 4..8 are free for C2's children).
core::Tree make_g4c_tree() {
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(p));

    core::Node c1;
    c1.text = "c1 summary fixture";
    c1.is_leaf = false;
    c1.own_embedding = make_emb({1.0F, 1.0F});
    t.add_node(std::move(c1));

    core::Node c2;
    c2.text = "C2 summary fixture";
    c2.is_leaf = false;
    c2.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(c2));

    core::Node c3;
    c3.text = "c3 summary fixture";
    c3.is_leaf = false;
    c3.own_embedding = make_emb({-1.0F, 1.0F});
    t.add_node(std::move(c3));

    core::Node a;
    a.text = "a fact alpha";
    a.is_leaf = true;
    a.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(a));

    core::Node b;
    b.text = "b fact beta";
    b.is_leaf = true;
    b.own_embedding = make_emb({0.0F, 1.0F});
    t.add_node(std::move(b));

    core::Node c;
    c.text = "c fact gamma";
    c.is_leaf = true;
    c.own_embedding = make_emb({0.7F, 0.7F});
    t.add_node(std::move(c));

    core::Node d;
    d.text = "d fact delta";
    d.is_leaf = true;
    d.own_embedding = make_emb({0.3F, 0.3F});
    t.add_node(std::move(d));

    core::Node e;
    e.text = "e fact epsilon";
    e.is_leaf = true;
    e.own_embedding = make_emb({0.9F, 0.1F});
    t.add_node(std::move(e));

    core::Node c1a;
    c1a.text = "c1 fact alpha";
    c1a.is_leaf = true;
    c1a.own_embedding = make_emb({0.5F, 0.5F});
    t.add_node(std::move(c1a));

    core::Node c3a;
    c3a.text = "c3 fact alpha";
    c3a.is_leaf = true;
    c3a.own_embedding = make_emb({-0.5F, -0.5F});
    t.add_node(std::move(c3a));

    t.node(0).child_ids = {1, 2, 3};
    t.node(1).child_ids = {9};
    t.node(2).child_ids = {4, 5, 6, 7, 8};
    t.node(3).child_ids = {10};

    t.set_root(0);
    return t;
}

// G6 sweep arena: P(0) -> C1(1), C2(2); C2 -> leaves 3,4,5,6; C1 -> leaf 7.
// The exact 2-dim embeddings are chosen so the canonical DP lands on the
// hand-computed values the sweep assertions rely on:
//   fid(C2) = [-0.2, 0.2]  (norm ≈ 0.2828), loss(C2) ≈ 0.2828
//   fid(P)  = [-0.1, 0.1]  (norm ≈ 0.1414), loss(P)  ≈ 0.2828
//   fid(C1) = [0, 0]       (norm 0),        loss(C1) = 0
core::Tree make_g6_tree() {
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.6F, 0.4F});
    t.add_node(std::move(p));

    core::Node c1;
    c1.text = "C1";
    c1.is_leaf = false;
    c1.own_embedding = make_emb({0.5F, 0.5F});
    t.add_node(std::move(c1));

    core::Node c2;
    c2.text = "C2";
    c2.is_leaf = false;
    c2.own_embedding = make_emb({0.7F, 0.3F});
    t.add_node(std::move(c2));

    core::Node l3;
    l3.text = "leaf3";
    l3.is_leaf = true;
    l3.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(l3));

    core::Node l4;
    l4.text = "leaf4";
    l4.is_leaf = true;
    l4.own_embedding = make_emb({0.0F, 1.0F});
    t.add_node(std::move(l4));

    core::Node l5;
    l5.text = "leaf5";
    l5.is_leaf = true;
    l5.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(l5));

    core::Node l6;
    l6.text = "leaf6";
    l6.is_leaf = true;
    l6.own_embedding = make_emb({0.0F, 1.0F});
    t.add_node(std::move(l6));

    core::Node l7;
    l7.text = "leaf7";
    l7.is_leaf = true;
    l7.own_embedding = make_emb({0.5F, 0.5F});
    t.add_node(std::move(l7));

    t.node(0).child_ids = {1, 2};
    t.node(1).child_ids = {7};
    t.node(2).child_ids = {3, 4, 5, 6};

    t.set_root(0);
    return t;
}

// G2c flatten-gate arena: P(0) with SEVEN children (at the default cap) — C2(1,
// internal, depth 2) plus six leaves (5..10). C2 breaches the depth median (2 >
// 0+1) but the flatten is BARRED by the cap (P.child_ids.size() == 7 is not <
// 7), so the machine falls through to step 2 (7 not > 7: no-op) and step 3 (all
// children loss 0: no candidate) and lands on step 4's RC2 floor (0), which both
// attempts fail. C2's embedding equals its children's mean, so the DP leaves
// every child at zero fidelity/loss.
core::Tree make_flatten_gate_tree() {
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(p));  // 0

    core::Node c2;
    c2.text = "C2 summary";
    c2.is_leaf = false;
    c2.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(c2));  // 1

    core::Node g;
    g.text = "G summary";
    g.is_leaf = false;
    g.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(g));  // 2

    core::Node x;
    x.text = "x fact leaf child";
    x.is_leaf = true;
    x.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(x));  // 3

    core::Node l;
    l.text = "L fact leaf";
    l.is_leaf = true;
    l.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(l));  // 4

    for (std::size_t i = 5; i <= 10; ++i) {
        core::Node leaf;
        leaf.text = "leaf " + std::to_string(i);
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({0.0F, 1.0F});
        t.add_node(std::move(leaf));
    }

    t.node(0).child_ids = {1, 5, 6, 7, 8, 9, 10};
    t.node(1).child_ids = {2, 3};
    t.node(2).child_ids = {4};

    t.set_root(0);
    return t;
}

// G4f LLM-path P-capacity-gate arena: P(0) with SEVEN children (at the cap) —
// C1(1), C2(2), C3(3), C4(4) internal plus three leaves (5..7). C2 holds FOUR
// leaf children (8..11) — |S| = 4 < k_min routes the step-3 regroup to the LLM
// path. With the sibling losses hand-set to 0.5/3.0/0.5/0.5 the median is 0.5
// (threshold 1.5) and C2 is the ONLY loss anomaly. The scripted 2-group cluster
// (both non-singleton) would append ONE new sibling of C2 under P — pushing P
// from 7 to 8 children — so the P-capacity gate defers with the tree untouched.
core::Tree make_llm_p_gate_tree() {
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(p));  // 0

    core::Node c1;
    c1.text = "c1 summary fixture";
    c1.is_leaf = false;
    c1.own_embedding = make_emb({1.0F, 1.0F});
    t.add_node(std::move(c1));  // 1

    core::Node c2;
    c2.text = "C2 summary fixture";
    c2.is_leaf = false;
    c2.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(c2));  // 2

    core::Node c3;
    c3.text = "c3 summary fixture";
    c3.is_leaf = false;
    c3.own_embedding = make_emb({-1.0F, 1.0F});
    t.add_node(std::move(c3));  // 3

    core::Node c4;
    c4.text = "c4 summary fixture";
    c4.is_leaf = false;
    c4.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(c4));  // 4

    for (std::size_t i = 5; i <= 7; ++i) {
        core::Node leaf;
        leaf.text = "leaf " + std::to_string(i);
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({0.0F, 1.0F});
        t.add_node(std::move(leaf));
    }

    core::Node a;
    a.text = "a fact alpha";
    a.is_leaf = true;
    a.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(a));  // 8
    core::Node b;
    b.text = "b fact beta";
    b.is_leaf = true;
    b.own_embedding = make_emb({0.0F, 1.0F});
    t.add_node(std::move(b));  // 9
    core::Node c;
    c.text = "c fact gamma";
    c.is_leaf = true;
    c.own_embedding = make_emb({0.7F, 0.7F});
    t.add_node(std::move(c));  // 10
    core::Node d;
    d.text = "d fact delta";
    d.is_leaf = true;
    d.own_embedding = make_emb({0.3F, 0.3F});
    t.add_node(std::move(d));  // 11
    core::Node c1a;
    c1a.text = "c1 fact alpha";
    c1a.is_leaf = true;
    c1a.own_embedding = make_emb({0.5F, 0.5F});
    t.add_node(std::move(c1a));  // 12
    core::Node c3a;
    c3a.text = "c3 fact alpha";
    c3a.is_leaf = true;
    c3a.own_embedding = make_emb({-0.5F, -0.5F});
    t.add_node(std::move(c3a));  // 13
    core::Node c4a;
    c4a.text = "c4 fact alpha";
    c4a.is_leaf = true;
    c4a.own_embedding = make_emb({0.5F, 0.5F});
    t.add_node(std::move(c4a));  // 14

    t.node(0).child_ids = {1, 2, 3, 4, 5, 6, 7};
    t.node(1).child_ids = {12};
    t.node(2).child_ids = {8, 9, 10, 11};
    t.node(3).child_ids = {13};
    t.node(4).child_ids = {14};

    t.set_root(0);
    return t;
}

// G3c merge-loop arena: P(8) with EIGHT leaf children (0..7) whose embeddings are
// the 8-dim standard basis vectors — pairwise cosine 0, so Leiden yields eight
// singletons and the merge loop folds the first pair ({0,1}) into the ONE
// 2-member group, leaving P at arity 7 (the group + six singletons). The leaves
// are the first arena ids so leaves_covered_exactly_once applies.
core::Tree make_merge_loop_tree() {
    core::Tree t;
    for (std::size_t i = 0; i < 8; ++i) {
        core::Node leaf;
        leaf.text = "m" + std::to_string(i);
        leaf.is_leaf = true;
        std::vector<float> v(8, 0.0F);
        v[i] = 1.0F;
        leaf.own_embedding = make_emb(std::move(v));
        t.add_node(std::move(leaf));
    }

    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F});
    t.add_node(std::move(p));  // 8

    t.node(8).child_ids = {0, 1, 2, 3, 4, 5, 6, 7};
    t.set_root(8);
    return t;
}

// G3d repack arena: P(32) with THIRTY-TWO leaf children (0..31) in eight tight
// 4-member clusters (cluster c at angle c·45°, members ±1.5° apart). Leiden
// yields the eight clusters; no pair of 4-member groups merges under cap 7
// (4+4 = 8 > 7), so the terminal sequential repack flattens 0..31 and refills
// five bins of capacity 7: (7,7,7,7,4) — five new group nodes. The leaves are
// the first arena ids so leaves_covered_exactly_once applies.
core::Tree make_repack_tree() {
    core::Tree t;
    constexpr double kPi = 3.14159265358979323846;
    for (std::size_t c = 0; c < 8; ++c) {
        const double theta_c = static_cast<double>(c) * 45.0 * kPi / 180.0;
        for (std::size_t k = 0; k < 4; ++k) {
            const double delta = (static_cast<double>(k) - 1.5) * 1.5 * kPi / 180.0;
            const double theta = theta_c + delta;
            core::Node leaf;
            leaf.text = "c" + std::to_string(c) + "m" + std::to_string(k);
            leaf.is_leaf = true;
            leaf.own_embedding =
                make_emb({static_cast<float>(std::cos(theta)),
                          static_cast<float>(std::sin(theta))});
            t.add_node(std::move(leaf));
        }
    }

    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(p));  // 32

    std::vector<core::NodeId> children;
    children.reserve(32);
    for (std::size_t i = 0; i < 32; ++i) {
        children.push_back(static_cast<core::NodeId>(i));
    }
    t.node(32).child_ids = children;
    t.set_root(32);
    return t;
}

// G3e infeasible-packing arena: P(50) with FIFTY leaf children (0..49) — m = 50
// > 49 = arity_cap², so no ≤7-group partition can hold them; the helper's best
// effort (the repack's ceil(50/7) = 8 bins) still exceeds the cap and the
// call-site guard defers with the tree untouched. The leaves are the first arena
// ids so leaves_covered_exactly_once applies.
core::Tree make_infeasible_tree() {
    core::Tree t;
    for (std::size_t i = 0; i < 50; ++i) {
        core::Node leaf;
        leaf.text = "leaf " + std::to_string(i);
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({static_cast<float>(i + 1), 0.0F});
        t.add_node(std::move(leaf));
    }

    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(p));  // 50

    std::vector<core::NodeId> children;
    children.reserve(50);
    for (std::size_t i = 0; i < 50; ++i) {
        children.push_back(static_cast<core::NodeId>(i));
    }
    t.node(50).child_ids = children;
    t.set_root(50);
    return t;
}

// -----------------------------------------------------------------------------------
// G1 — needs_maintenance gate (ADR-0006 §3): a pure predicate over stored state —
// node.loss > lambda_loss · cal.loss_baseline OR ||node.fidelity|| >
// lambda_fid · cal.fidelity_baseline, both STRICT; an empty fidelity contributes
// norm 0 and never throws.
// -----------------------------------------------------------------------------------
void run_g1_needs_maintenance_gate() {
    const core::Calibration cal;  // loss_baseline = 1, fidelity_baseline = 1
    const maintain::MaintainOptions opts;  // lambda_loss = 2, lambda_fid = 2

    // Loss leg: 5 > 2·1 breaches.
    {
        core::Node n;
        n.loss = 5.0F;
        CHECK(maintain::needs_maintenance(n, cal, opts),
              "loss = 5 vs 2·1 must breach the loss leg", "g1-loss");
    }

    // Fidelity leg: ||{3,4}|| = 5 > 2·1 breaches.
    {
        core::Node n;
        n.fidelity = {3.0F, 4.0F};
        CHECK(maintain::needs_maintenance(n, cal, opts),
              "||fidelity|| = 5 vs 2·1 must breach the fidelity leg", "g1-fid");
    }

    // The exact boundary 2.0 is NOT a breach (strict >).
    {
        core::Node n;
        n.loss = 2.0F;
        CHECK(!maintain::needs_maintenance(n, cal, opts),
              "loss exactly 2.0 with lambda_loss 2 must not breach (strict >)", "g1-exact");
    }

    // Below both baselines.
    {
        core::Node n;
        n.loss = 1.0F;
        CHECK(!maintain::needs_maintenance(n, cal, opts),
              "loss 1 below 2·1 must not breach", "g1-below");
    }

    // Empty fidelity (a leaf, or a node the DP has not touched): norm 0, never
    // gated, and the predicate must not throw.
    {
        core::Node n;
        bool threw = false;
        bool result = false;
        try {
            result = maintain::needs_maintenance(n, cal, opts);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(!result, "empty fidelity contributes norm 0: never gated", "g1-empty");
        CHECK(!threw, "an empty fidelity must not throw", "g1-empty");
    }
}

// -----------------------------------------------------------------------------------
// G1b — needs_maintenance arity leg (ADR-0004 §2b): an internal node holding more
// than opts.arity_cap children is ALWAYS due, even with healthy metric legs; a
// node at exactly the cap is not; a leaf (empty child_ids) is never gated.
// -----------------------------------------------------------------------------------
void run_needs_maintenance_arity_leg() {
    const core::Calibration cal;  // loss_baseline = 1, fidelity_baseline = 1
    const maintain::MaintainOptions opts;  // lambda_loss = 2, lambda_fid = 2, arity_cap = 7

    // 8 children with healthy metrics: only the arity leg can fire.
    {
        core::Node n;
        n.child_ids = {1, 2, 3, 4, 5, 6, 7, 8};
        CHECK(maintain::needs_maintenance(n, cal, opts),
              "8 children with healthy metrics must breach the arity leg", "g1b-arity");
    }

    // Exactly 7 children (at the cap): 7 > 7 is false, metrics healthy.
    {
        core::Node n;
        n.child_ids = {1, 2, 3, 4, 5, 6, 7};
        CHECK(!maintain::needs_maintenance(n, cal, opts),
              "7 children (at the cap) must not breach the arity leg", "g1b-at-cap");
    }

    // A leaf: empty child_ids (0 > 7 is false), metrics healthy.
    {
        core::Node n;
        n.is_leaf = true;
        CHECK(!maintain::needs_maintenance(n, cal, opts),
              "a leaf (0 children) must not breach the arity leg", "g1b-leaf");
    }
}

// -----------------------------------------------------------------------------------
// G2 — step 1 depth-anomaly flatten: C2's subtree is deeper than the sibling
// median + delta, so its deepest grandchild G is promoted to P and both affected
// summaries are rewritten bottom-up (C2 first, then P), with depths refreshed.
// -----------------------------------------------------------------------------------
void run_g2_depth_anomaly_flatten() {
    core::Tree tree = make_flatten_tree();
    core::compute_fidelity_loss(tree, 2);   // canonical state, as in production
    core::compute_subtree_depths(tree);     // depths DP-fresh: G=1, C2=2, C1=0
    FakeEmbedder emb(2);
    FakeLLM llm({"draft c2", "draft p"});

    const maintain::MaintainResult res =
        maintain::maintain_subtree(tree, emb, llm, maintain::MaintainOptions{}, 0, {});

    CHECK(res.flattened, "the depth anomaly must fire the flatten", "g2-flatten");
    CHECK(!res.regrouped && !res.deferred && !res.truncated && !res.restructure_needed,
          "no other flag may fire alongside the flatten", "g2-flatten");
    CHECK(tree.node(2).child_ids == std::vector<core::NodeId>({5}),
          "G must be removed from C2's children (X stays)", "g2-flatten");
    CHECK(tree.node(0).child_ids == std::vector<core::NodeId>({1, 2, 3}),
          "G must be appended to P's children after C2", "g2-flatten");

    // Two summarizes bottom-up: C2, then P — observable in call ORDER.
    CHECK(llm.call_count() == 2, "flatten must rewrite exactly C2 and P", "g2-order");
    CHECK(llm.remaining() == 0, "both script entries must be consumed", "g2-order");
    CHECK(llm.requests().size() == 2, "two recorded requests", "g2-order");
    CHECK(contains(llm.requests()[0][1].content, "x fact leaf child"),
          "the FIRST summarize must be C2: its remaining child X's text is in the prompt",
          "g2-order");
    CHECK(contains(llm.requests()[1][1].content, "G summary"),
          "the SECOND summarize must be P: promoted G's text is in the prompt",
          "g2-order");
    CHECK(contains(llm.requests()[1][1].content, "draft c2"),
          "P's prompt must carry C2's FRESHLY REWRITTEN summary (bottom-up order)",
          "g2-order");

    // Depths refreshed by the promotion: G(3) and C2(2) are both one level deep now.
    CHECK(tree.node(3).subtree_depth == 1, "G must sit at depth 1 under P", "g2-depths");
    CHECK(tree.node(2).subtree_depth == 1, "C2 must sit at depth 1 under P", "g2-depths");
    CHECK(tree.node(0).subtree_depth == 2, "P's depth must be recomputed to 2", "g2-depths");

    // The post-call arena must stay DP-consistent (the final summarize recomputed
    // the whole tree; an independent recompute must not throw).
    CHECK(!throws_logic_error([&] { core::compute_fidelity_loss(tree, 2); }),
          "the flattened arena must stay DP-consistent", "g2-dp");
}

// -----------------------------------------------------------------------------------
// G2b — flatten SKIPPED: the breacher C2 has exactly ONE child, so promoting it
// would strand C2 as a childless internal (the arena has no node deletion). The
// machine falls through and the RC2 floor (step 4) runs instead; with a floor of
// 0 no draft can land P's fidelity strictly below it, so both attempts fail.
// -----------------------------------------------------------------------------------
void run_g2b_flatten_skipped() {
    core::Tree tree = make_skip_flatten_tree();
    core::compute_fidelity_loss(tree, 2);
    core::compute_subtree_depths(tree);
    FakeEmbedder emb(2);
    FakeLLM llm({"draft1", "draft2"});

    // delta = 0 makes C2 (depth 1) breach the sibling median 0 — exercising the
    // "breacher with < 2 children" skip; with the default delta = 1 the median of
    // {0, 1} would be 0 too, but 1 > 0+1 is false and no breacher would exist.
    const maintain::MaintainResult res = maintain::maintain_subtree(
        tree, emb, llm, maintain::MaintainOptions{.delta = 0}, 0, {});

    CHECK(!res.flattened, "the one-child breacher must NOT be flattened", "g2b-skip");
    CHECK(res.restructure_needed, "the flow must continue to RC2 and fail both attempts",
          "g2b-rc2");
    CHECK(!res.truncated, "the failing drafts must be in-budget, not truncated", "g2b-rc2");
    CHECK(!res.regrouped && !res.deferred, "no regroup/defer flag may fire", "g2b-rc2");
    CHECK(llm.call_count() == 2, "exactly two RC2 summarize attempts", "g2b-rc2");
    CHECK(tree.node(0).child_ids == std::vector<core::NodeId>({3, 1}),
          "P's children must be untouched", "g2b-skip");
    CHECK(tree.node(1).child_ids == std::vector<core::NodeId>({2}),
          "C2's children must be untouched", "g2b-skip");
}

// -----------------------------------------------------------------------------------
// G2c — the flatten gate (ADR-0004 §2b): a depth-anomaly breacher whose parent P
// is AT the arity cap is NOT promoted — appending G* would breach the cap — so
// the machine falls through to step 2 (7 not > 7: no-op), step 3 (no loss
// anomaly: no candidate) and lands on step 4's RC2 floor (0), which both
// attempts fail. The essential assertions: no promotion happened and P's arity
// stays at 7.
// -----------------------------------------------------------------------------------
void run_flatten_gate() {
    core::Tree tree = make_flatten_gate_tree();
    core::compute_fidelity_loss(tree, 2);   // canonical state, as in production
    core::compute_subtree_depths(tree);     // depths DP-fresh: C2=2, G=1, leaves=0
    FakeEmbedder emb(2);
    FakeLLM llm({"d1", "d2"});

    const maintain::MaintainResult res =
        maintain::maintain_subtree(tree, emb, llm, maintain::MaintainOptions{}, 0, {});

    CHECK(!res.flattened, "the at-cap P must NOT promote the breacher", "g2c-gate");
    CHECK(!res.regrouped && !res.deferred, "no regroup/defer flag may fire", "g2c-gate");
    CHECK(res.restructure_needed,
          "the flow must fall through to RC2 and fail both attempts", "g2c-rc2");
    CHECK(!res.truncated, "the failing drafts must be in-budget, not truncated", "g2c-rc2");
    CHECK(tree.node(0).child_ids == std::vector<core::NodeId>({1, 5, 6, 7, 8, 9, 10}),
          "P's arity must stay at 7 (no promotion, no breach)", "g2c-unchanged");
    CHECK(tree.node(1).child_ids == std::vector<core::NodeId>({2, 3}),
          "C2's children must be untouched (G* not promoted)", "g2c-unchanged");
    CHECK(llm.call_count() == 2, "exactly two RC2 summarize attempts", "g2c-calls");
}

// -----------------------------------------------------------------------------------
// G3 — step 2 arity regroup (ADR-0004 §2b): more than 7 children is repaired by
// the deterministic Leiden regroup — cluster_children_into_groups bounds BOTH the
// group count and every group's size by the cap, then the groups are materialized
// UNIFORMLY under P: singleton members stay direct children, every ≥2-member
// group becomes a NEW group node. The 8 collinear leaves cluster into one
// 7-member group {1,3,4,5,6,7,8} (the bisection peels {2} off) plus the singleton
// {2}: P ends at arity 2 with the new group node 9 first, then the singleton.
// -----------------------------------------------------------------------------------
void run_g3_arity_regrouped() {
    core::Tree tree = make_arity_tree();
    FakeEmbedder emb(2);
    FakeLLM llm({"d9", "dP"});

    const maintain::MaintainResult res =
        maintain::maintain_subtree(tree, emb, llm, maintain::MaintainOptions{}, 0, {});

    CHECK(res.regrouped, "arity > 7 must fire the deterministic regroup", "g3-regroup");
    CHECK(!res.deferred, "the regroup must not defer (m = 8 <= 49 = cap²)", "g3-regroup");
    CHECK(!res.flattened && !res.truncated && !res.restructure_needed,
          "no other flag may fire alongside the regroup", "g3-regroup");

    const core::NodeId root = tree.root();
    CHECK(tree.node(root).child_ids == std::vector<core::NodeId>({9, 2}),
          "P must hold the new group node then the singleton (arity 2)", "g3-materialize");
    CHECK(tree.node(root).child_ids.size() == 2,
          "P's arity must be the group count 2 (<= 7)", "g3-materialize");
    CHECK(!tree.node(9).is_leaf, "the group node must be internal", "g3-materialize");
    CHECK(tree.node(9).child_ids == std::vector<core::NodeId>({1, 3, 4, 5, 6, 7, 8}),
          "the group node must fold the 7-member group", "g3-materialize");
    CHECK(tree.node(9).text == "d9", "the group node must carry its fresh draft",
          "g3-materialize");
    CHECK(tree.node(2).is_leaf, "the singleton member must stay a direct leaf child",
          "g3-materialize");
    CHECK(tree.node(root).text == "dP", "P must carry its fresh draft", "g3-materialize");
    CHECK(node_count(tree) == 10, "8 leaves + group + root = 10 nodes", "g3-materialize");

    CHECK(all_leaves_reachable(tree, 8), "all 8 leaves must be reachable from the root",
          "g3-invariants");
    CHECK(no_orphan(tree), "no node may be orphaned", "g3-invariants");
    CHECK(llm.call_count() == 2, "summarize the group node then P = 2 calls", "g3-calls");

    // Determinism: the same call on a fresh arena must reproduce the identical shape.
    core::Tree tree2 = make_arity_tree();
    FakeEmbedder emb2(2);
    FakeLLM llm2({"d9", "dP"});
    (void)maintain::maintain_subtree(tree2, emb2, llm2, maintain::MaintainOptions{}, 0, {});
    CHECK(snapshot_equal(snapshot_tree(tree, 10), snapshot_tree(tree2, 10)),
          "a second identical call must reproduce the identical arena", "g3-determinism");
}

// -----------------------------------------------------------------------------------
// G3c — step 2 merge loop (helper path (a)): eight well-separated members (8-dim
// basis vectors, pairwise cosine 0) make Leiden yield eight singletons; the merge
// loop folds the first pair ({0,1}) into the ONE 2-member group, leaving P at
// arity 7 (the group + six singletons).
// -----------------------------------------------------------------------------------
void run_step2_merge_loop() {
    core::Tree tree = make_merge_loop_tree();
    core::compute_fidelity_loss(tree, 8);
    FakeEmbedder emb(8);
    FakeLLM llm({"d9", "dP"});

    const maintain::MaintainResult res =
        maintain::maintain_subtree(tree, emb, llm, maintain::MaintainOptions{}, 8, {});

    CHECK(res.regrouped, "the arity breach must fire the deterministic regroup", "merge");
    CHECK(!res.deferred, "the regroup must not defer", "merge");
    CHECK(tree.node(8).child_ids == std::vector<core::NodeId>({9, 2, 3, 4, 5, 6, 7}),
          "P must hold the merged group then the six singletons (arity 7)", "merge");
    CHECK(tree.node(8).child_ids.size() == 7,
          "P's arity must be exactly 7 after the merge", "merge");
    CHECK(tree.node(9).child_ids == std::vector<core::NodeId>({0, 1}),
          "the merge loop must fold exactly the first pair {0,1}", "merge");
    CHECK(node_count(tree) == 10, "8 leaves + group + root = 10 nodes", "merge");
    CHECK(all_leaves_reachable(tree, 8), "all 8 leaves must be reachable", "merge");
    CHECK(leaves_covered_exactly_once(tree, 8), "each leaf must be covered exactly once",
          "merge");
    CHECK(no_orphan(tree), "no node may be orphaned", "merge");
    CHECK(llm.call_count() == 2, "summarize the group node then P = 2 calls", "merge");
}

// -----------------------------------------------------------------------------------
// G3d — step 2 terminal sequential repack (helper path (b)): thirty-two members in
// eight tight 4-member clusters. Leiden yields the eight clusters; no pair of
// 4-member groups merges under cap 7 (4+4 = 8 > 7), the split is a no-op, and the
// terminal repack flattens 0..31 and refills five bins of capacity 7:
// (7,7,7,7,4) — five new group nodes. (Observed pre-repack shape: the eight
// 4-member clusters in id order; the repack's flatten order is (group id, member
// id), so the bins come out as [0..6], [7..13], [14..20], [21..27], [28..31].)
// -----------------------------------------------------------------------------------
void run_step2_repack_stuck_shape() {
    core::Tree tree = make_repack_tree();
    core::compute_fidelity_loss(tree, 2);
    FakeEmbedder emb(2);
    FakeLLM llm({});

    const maintain::MaintainResult res =
        maintain::maintain_subtree(tree, emb, llm, maintain::MaintainOptions{}, 32, {});

    CHECK(res.regrouped, "the arity breach must fire the deterministic regroup", "repack");
    CHECK(!res.deferred, "the regroup must not defer (m = 32 <= 49 = cap²)", "repack");
    CHECK(tree.node(32).child_ids == std::vector<core::NodeId>({33, 34, 35, 36, 37}),
          "P must hold the five new group nodes in creation order", "repack");
    CHECK(tree.node(32).child_ids.size() == 5,
          "P's arity must be the 5 repack bins (<= 7)", "repack");
    CHECK(tree.node(33).child_ids == std::vector<core::NodeId>({0, 1, 2, 3, 4, 5, 6}),
          "bin 0 must hold 7 members", "repack");
    CHECK(tree.node(34).child_ids == std::vector<core::NodeId>({7, 8, 9, 10, 11, 12, 13}),
          "bin 1 must hold 7 members", "repack");
    CHECK(tree.node(35).child_ids == std::vector<core::NodeId>({14, 15, 16, 17, 18, 19, 20}),
          "bin 2 must hold 7 members", "repack");
    CHECK(tree.node(36).child_ids == std::vector<core::NodeId>({21, 22, 23, 24, 25, 26, 27}),
          "bin 3 must hold 7 members", "repack");
    CHECK(tree.node(37).child_ids == std::vector<core::NodeId>({28, 29, 30, 31}),
          "bin 4 must hold the remaining 4 members", "repack");
    CHECK(node_count(tree) == 38, "32 leaves + 5 group nodes + root = 38 nodes", "repack");
    CHECK(all_leaves_reachable(tree, 32), "all 32 leaves must be reachable", "repack");
    CHECK(leaves_covered_exactly_once(tree, 32), "each leaf must be covered exactly once",
          "repack");
    CHECK(no_orphan(tree), "no node may be orphaned", "repack");
    CHECK(llm.call_count() == 6, "summarize the 5 group nodes then P = 6 calls", "repack");
}

// -----------------------------------------------------------------------------------
// G3e — step 2 infeasible-packing deferral (helper path (c)): fifty members (m =
// 50 > 49 = arity_cap²) cannot fit in ≤ 7 groups of ≤ 7 members, so the helper's
// best effort (the repack's ceil(50/7) = 8 bins) still exceeds the cap and the
// call-site guard defers with the tree untouched and no LLM calls.
// -----------------------------------------------------------------------------------
void run_step2_infeasible_deferred() {
    core::Tree tree = make_infeasible_tree();
    core::compute_fidelity_loss(tree, 2);
    const TreeSnapshot before = snapshot_tree(tree, 51);
    FakeEmbedder emb(2);
    FakeLLM llm({});

    const maintain::MaintainResult res =
        maintain::maintain_subtree(tree, emb, llm, maintain::MaintainOptions{}, 50, {});

    CHECK(res.deferred, "m = 50 > 49 = cap² must defer the regroup", "infeasible");
    CHECK(!res.regrouped && !res.flattened && !res.truncated && !res.restructure_needed,
          "no other flag may fire alongside the deferral", "infeasible");
    CHECK(llm.call_count() == 0, "the deferral must not call the LLM", "infeasible");
    CHECK(snapshot_equal(before, snapshot_tree(tree, 51)),
          "the deferred pass must leave the arena's shape and texts untouched",
          "infeasible");
    CHECK(throws_out_of_range([&] { (void)tree.node(51); }),
          "the arena must not grow past the 51 fixture nodes", "infeasible");
}

// -----------------------------------------------------------------------------------
// G5 — step 4 RC2 floor, both attempts fail: children fidelity 0 (hand-set) makes
// the floor 1.5 × median(0, 0) = 0; each draft embeds to {-1,-1}, so the DP puts P
// at fidelity [0.5,0.5] − [−1,−1] = [1.5,1.5] (norm ≈ 2.12) which never falls
// below 0 → {truncated = false, restructure_needed = true}.
// -----------------------------------------------------------------------------------
void run_g5_rc2_floor_both_fail() {
    core::Tree tree = make_rc2_tree();
    // Hand-set the stored children fidelity the floor reads BEFORE any summarize.
    tree.node(1).fidelity = {0.0F, 0.0F};
    tree.node(2).fidelity = {0.0F, 0.0F};
    FakeEmbedder emb(2);
    emb.overrides["a fact alpha"] = {1.0F, 0.0F};
    emb.overrides["b fact beta"] = {0.0F, 1.0F};
    emb.overrides["draft1"] = {-1.0F, -1.0F};
    emb.overrides["draft2"] = {-1.0F, -1.0F};
    FakeLLM llm({"draft1", "draft2"});

    const maintain::MaintainResult res =
        maintain::maintain_subtree(tree, emb, llm, maintain::MaintainOptions{}, 0, {});

    CHECK(res.restructure_needed,
          "two attempts above the floor must ask the parent to regroup P", "g5-fail");
    CHECK(!res.truncated, "in-budget drafts: failure is the floor, not truncation", "g5-fail");
    CHECK(!res.flattened && !res.regrouped && !res.deferred,
          "no structural flag may fire", "g5-fail");
    CHECK(llm.call_count() == 2, "exactly two RC2 attempts", "g5-calls");

    // Mechanics after the LAST attempt: P's fidelity is DP-computed from draft2's
    // re-embed (the hand-set children values were overwritten by the DP).
    CHECK(tree.node(0).text == "draft2", "P's text must be the last attempt's draft",
          "g5-mechanics");
    CHECK(floats_approx(tree.node(0).fidelity, {1.5F, 1.5F}),
          "P's fidelity must be the draft2 DP value [1.5,1.5]", "g5-mechanics");
    CHECK(std::fabs(norm2(tree.node(0).fidelity) - std::sqrt(4.5F)) <= kTol,
          "||fidelity(P)|| must be ≈ 2.12, above the zero floor", "g5-mechanics");
}

// -----------------------------------------------------------------------------------
// G5b — truncation counts as failure: attempt 1's drafts both exceed the budget M,
// so the (E4) fallback hard-truncates (truncated = true) — a failed attempt even
// though the fidelity floor might have been reachable. Attempt 2 runs and succeeds
// with an in-budget draft embedded to [0.5,0.5]: children fidelity 1/1 (hand-set)
// make the floor 1.5 and P's post-DP fidelity lands at ~0 < 1.5.
// -----------------------------------------------------------------------------------
void run_g5b_truncation_counts_as_failure() {
    core::Tree tree = make_rc2_tree();
    // Hand-set unit-norm children fidelity: floor = 1.5 × median(1, 1) = 1.5.
    tree.node(1).fidelity = {1.0F, 0.0F};
    tree.node(2).fidelity = {0.0F, 1.0F};
    FakeEmbedder emb(2);
    emb.overrides["a fact alpha"] = {1.0F, 0.0F};
    emb.overrides["b fact beta"] = {0.0F, 1.0F};
    emb.overrides["draft good"] = {0.5F, 0.5F};
    // M = 5, so the hard character limit is 4·M+3 = 23; both drafts are far past it
    // and past 4 chars/token, so they exceed the budget twice over.
    const std::string oversized1 =
        "this very first draft is far too long and will definitely exceed the token "
        "budget of the parent summary by a large margin";
    const std::string oversized2 =
        "this second draft remains far too long and still exceeds the budget by a "
        "very wide margin without any doubt";
    FakeLLM llm({oversized1, oversized2, "draft good"});

    const maintain::MaintainResult res =
        maintain::maintain_subtree(tree, emb, llm, maintain::MaintainOptions{}, 0, {});

    // Attempt 1 costs TWO calls (oversized draft -> ONE E4 re-prompt -> truncated);
    // attempt 2 costs ONE call (in-budget draft accepted).
    CHECK(llm.call_count() == 3,
          "truncating attempt 1 consumes two calls, the successful attempt 2 one",
          "g5b-calls");
    CHECK(all_flags_false(res),
          "the LAST attempt succeeds: the result must be the empty outcome", "g5b-result");
    CHECK(!res.truncated, "the last attempt is not truncated — truncated stays false",
          "g5b-result");
    CHECK(contains(llm.requests()[1][1].content, "Your previous response was"),
          "attempt 1's second call must be the E4 correction re-prompt", "g5b-e4");
    CHECK(tree.node(0).text == "draft good",
          "P's text must be the successful second attempt's draft", "g5b-mechanics");
    CHECK(emb_approx(tree.node(0).own_embedding, make_emb({0.5F, 0.5F})),
          "P's embedding must be the re-embed of the accepted draft", "g5b-mechanics");
    CHECK(floats_approx(tree.node(0).fidelity, {0.0F, 0.0F}),
          "P's post-DP fidelity must be ~0, below the 1.5 floor", "g5b-mechanics");
}

// -----------------------------------------------------------------------------------
// G5c — RC2 success in ONE call: an in-budget draft embedded to [0.5,0.5] lands
// P's DP fidelity at mean([1,0],[0,1]) − [0.5,0.5] = [0,0] ≈ 0 < floor 1.5, so the
// first attempt returns the empty outcome.
// -----------------------------------------------------------------------------------
void run_g5c_success_in_one_call() {
    core::Tree tree = make_rc2_tree();
    tree.node(1).fidelity = {1.0F, 0.0F};
    tree.node(2).fidelity = {0.0F, 1.0F};
    FakeEmbedder emb(2);
    emb.overrides["a fact alpha"] = {1.0F, 0.0F};
    emb.overrides["b fact beta"] = {0.0F, 1.0F};
    emb.overrides["draft good"] = {0.5F, 0.5F};
    FakeLLM llm({"draft good"});

    const maintain::MaintainResult res =
        maintain::maintain_subtree(tree, emb, llm, maintain::MaintainOptions{}, 0, {});

    CHECK(all_flags_false(res),
          "an attempt below the floor must return the empty outcome", "g5c-success");
    CHECK(llm.call_count() == 1, "success must happen on the first attempt", "g5c-calls");
    CHECK(llm.remaining() == 0, "the single script entry must be consumed", "g5c-calls");
    CHECK(floats_approx(tree.node(0).fidelity, {0.0F, 0.0F}),
          "P's post-DP fidelity must be ~0, strictly below the 1.5 floor", "g5c-mechanics");
    CHECK(tree.node(0).text == "draft good", "P's text must be the accepted draft",
          "g5c-mechanics");
    CHECK(emb_approx(tree.node(0).own_embedding, make_emb({0.5F, 0.5F})),
          "P's embedding must be the re-embed of the accepted draft", "g5c-mechanics");
}

// -----------------------------------------------------------------------------------
// G7 — fail-fast guards: every contract violation throws BEFORE any LLM call and
// before any mutation. P nonexistent -> std::out_of_range (propagated as-is); P a
// leaf or a childless internal -> std::logic_error; embedder.dim() == 0 ->
// std::logic_error.
// -----------------------------------------------------------------------------------
void run_g7_guards() {
    // P is a leaf -> std::logic_error.
    {
        core::Tree tree = make_rc2_tree();
        FakeEmbedder emb(2);
        FakeLLM llm({});
        const bool threw = throws_logic_error([&] {
            (void)maintain::maintain_subtree(tree, emb, llm, maintain::MaintainOptions{}, 1,
                                             {});
        });
        CHECK(threw, "P being a leaf must throw std::logic_error", "g7-leaf");
        CHECK(llm.call_count() == 0,
              "the leaf guard must fire before any LLM call", "g7-leaf");
    }

    // P is an internal node with no children -> std::logic_error.
    {
        core::Tree tree;
        core::Node p;
        p.text = "orphan";
        p.is_leaf = false;
        p.own_embedding = make_emb({0.0F, 0.0F});
        tree.add_node(std::move(p));
        tree.set_root(0);
        FakeEmbedder emb(2);
        FakeLLM llm({});
        const bool threw = throws_logic_error([&] {
            (void)maintain::maintain_subtree(tree, emb, llm, maintain::MaintainOptions{}, 0,
                                             {});
        });
        CHECK(threw, "a childless internal P must throw std::logic_error", "g7-childless");
        CHECK(llm.call_count() == 0,
              "the childless guard must fire before any LLM call", "g7-childless");
    }

    // P does not exist -> std::out_of_range (a std::logic_error subclass), propagated.
    {
        core::Tree tree = make_rc2_tree();
        FakeEmbedder emb(2);
        FakeLLM llm({});
        const bool threw = throws_out_of_range([&] {
            (void)maintain::maintain_subtree(tree, emb, llm, maintain::MaintainOptions{}, 99,
                                             {});
        });
        CHECK(threw, "a nonexistent P must throw std::out_of_range", "g7-missing");
        CHECK(llm.call_count() == 0,
              "the missing-P guard must fire before any LLM call", "g7-missing");
    }

    // embedder.dim() == 0 -> std::logic_error.
    {
        core::Tree tree = make_rc2_tree();
        FakeEmbedder emb(0);
        FakeLLM llm({});
        const bool threw = throws_logic_error([&] {
            (void)maintain::maintain_subtree(tree, emb, llm, maintain::MaintainOptions{}, 0,
                                             {});
        });
        CHECK(threw, "embedder.dim() == 0 must throw std::logic_error", "g7-dim");
        CHECK(llm.call_count() == 0,
              "the embedder-dim guard must fire before any LLM call", "g7-dim");
    }
}

// -----------------------------------------------------------------------------------
// G4 — step 3 RC3 loss-anomaly regroup (ADR-0005 §4.1, ADR-0006 §3a): a child whose
// stored loss exceeds 3 × the sibling median is regrouped — its children are
// LLM-clustered and the FIRST non-singleton group re-purposes the anomalous child
// (its members, then the singleton members in their original relative order). With
// only ONE non-singleton group in the response no sibling node is materialized:
// C2 absorbs {4,5} ∪ {6}, P keeps its child set, and the regroup re-summarizes
// bottom-up C2, then P.
// -----------------------------------------------------------------------------------
void run_g4_rc3_regroup_mechanics() {
    core::Tree tree = make_g4_tree();
    core::compute_fidelity_loss(tree, 2);  // canonical DP state, as in production
    // Hand-set the stored child losses the step-3 gate reads BEFORE any summarize:
    // median 0.5 -> 3× = 1.5, so C2's 3.0 breaches the loss-anomaly leg (the only
    // trigger — no flagged children are passed).
    tree.node(1).loss = 0.5F;
    tree.node(2).loss = 3.0F;
    tree.node(3).loss = 0.5F;
    FakeEmbedder emb(2);
    emb.overrides["a fact alpha"] = {1.0F, 0.0F};
    emb.overrides["b fact beta"] = {0.0F, 1.0F};
    emb.overrides["c fact gamma"] = {0.7F, 0.7F};
    FakeLLM llm({"Group 1: 4; 5\nGroup 2: 6\n", "d1", "d2", "d3"});

    const maintain::MaintainResult res =
        maintain::maintain_subtree(tree, emb, llm, maintain::MaintainOptions{}, 0, {});

    CHECK(res.regrouped, "C2's loss anomaly must fire the step-3 regroup", "g4-regroup");
    CHECK(!res.flattened && !res.deferred && !res.truncated && !res.restructure_needed,
          "no other flag may fire alongside the regroup", "g4-regroup");

    // Materialization: C2 is re-purposed — the first non-singleton group {4,5}, then
    // the singleton {6} in its original order. The arena gains NO sibling node: with
    // one non-singleton group the regroup re-purposes C_k rather than materializing.
    CHECK(tree.node(2).child_ids == std::vector<core::NodeId>({4, 5, 6}),
          "C2 must hold the first non-singleton group followed by the singleton",
          "g4-repurpose");
    CHECK(tree.node(2).text == "d1", "C2 must carry its freshly rewritten draft",
          "g4-repurpose");
    CHECK(tree.node(0).child_ids == std::vector<core::NodeId>({1, 2, 3}),
          "P must keep its original children (no sibling node materialized)",
          "g4-materialize");
    CHECK(throws_out_of_range([&] { (void)tree.node(9); }),
          "the arena must not grow past the 9 fixture nodes", "g4-materialize");

    // Call order: clustering (request 0), C2's summarize (request 1), P's summarize
    // (request 2) — 3 LLM calls; the script's 4th entry stays unused.
    CHECK(llm.call_count() == 3, "clustering + C2 + P = 3 calls", "g4-order");
    CHECK(llm.remaining() == 1, "the extra script entry must remain unused", "g4-order");
    CHECK(contains(llm.requests()[1][1].content, "c fact gamma"),
          "the FIRST summarize must be C2: all three of its children are in the prompt",
          "g4-order");
    CHECK(contains(llm.requests()[2][1].content, "Child 2: d1"),
          "P's prompt must carry C2's freshly rewritten draft (bottom-up order)",
          "g4-order");
    CHECK(!contains(llm.requests()[2][1].content, "C2 summary fixture"),
          "P's prompt must NOT carry C2's fixture text", "g4-order");

    // The clustering prompt: one `Child <n>: <id>: <text>` line per member plus the
    // two locked rules of the clustering contract.
    CHECK(contains(llm.requests()[0][0].content, "at most 7"),
          "the clustering system prompt must carry the 7-per-group cap", "g4-cluster");
    CHECK(contains(llm.requests()[0][0].content, "exactly one group"),
          "the clustering system prompt must require exhaustive single assignment",
          "g4-cluster");
    CHECK(contains(llm.requests()[0][1].content, "Child 1: 4: a fact alpha") &&
              contains(llm.requests()[0][1].content, "Child 2: 5: b fact beta") &&
              contains(llm.requests()[0][1].content, "Child 3: 6: c fact gamma"),
          "the clustering user message must carry one labeled line per member",
          "g4-cluster");

    // The post-call arena must stay DP-consistent (the final summarize recomputed the
    // whole tree; an independent recompute must not throw).
    CHECK(!throws_logic_error([&] { core::compute_fidelity_loss(tree, 2); }),
          "the regrouped arena must stay DP-consistent", "g4-dp");
}

// -----------------------------------------------------------------------------------
// G4b — the flagged-child leg of step 3: with every sibling at loss 0.5 there is NO
// numeric anomaly (median 0.5 -> 3× = 1.5 breaches nothing), yet passing C2 in
// flagged_children makes the regroup fire on the flag alone.
// -----------------------------------------------------------------------------------
void run_g4b_flag_triggers_regroup() {
    core::Tree tree = make_g4_tree();
    core::compute_fidelity_loss(tree, 2);  // canonical DP state, as in production
    // All children at the same loss: the numeric leg cannot fire.
    tree.node(1).loss = 0.5F;
    tree.node(2).loss = 0.5F;
    tree.node(3).loss = 0.5F;
    FakeEmbedder emb(2);
    emb.overrides["a fact alpha"] = {1.0F, 0.0F};
    emb.overrides["b fact beta"] = {0.0F, 1.0F};
    emb.overrides["c fact gamma"] = {0.7F, 0.7F};
    FakeLLM llm({"Group 1: 4; 5\nGroup 2: 6\n", "d1", "d2", "d3"});

    const maintain::MaintainResult res = maintain::maintain_subtree(
        tree, emb, llm, maintain::MaintainOptions{}, 0,
        std::unordered_set<core::NodeId>{2});

    CHECK(res.regrouped, "the flag alone must fire the step-3 regroup", "g4b-flag");
    CHECK(!res.flattened && !res.deferred && !res.truncated && !res.restructure_needed,
          "no other flag may fire alongside the regroup", "g4b-flag");
    CHECK(tree.node(2).child_ids == std::vector<core::NodeId>({4, 5, 6}),
          "C2 must be re-purposed exactly as in G4", "g4b-repurpose");
    CHECK(llm.call_count() == 3, "clustering + C2 + P = 3 calls", "g4b-calls");
}

// -----------------------------------------------------------------------------------
// G4c — the k_min regroup (step 3, |S| ≥ k_min): C2 carries FIVE leaf children
// (|S| = 5 ≥ k_min), so the loss anomaly routes to the deterministic Leiden
// regroup — cluster_children_into_groups + uniform materialization UNDER C_k (NOT
// the re-purpose shape): C_k.child_ids becomes [new group node ids] in helper
// order; P is NOT touched. The 5 leaves cluster into {4,8} and {5,6,7}: two new
// group nodes 11 and 12 under C2, C2's arity 2, P's child set unchanged.
// -----------------------------------------------------------------------------------
void run_g4c_kmin_regrouped() {
    core::Tree tree = make_g4c_tree();
    core::compute_fidelity_loss(tree, 2);  // canonical DP state, as in production
    // The step-3 gate reads stored child losses BEFORE any summarize; C2 is the
    // loss anomaly (3.0 > 3 × median(0.5, 0.5, 0.5) = 1.5), exactly as in G4.
    tree.node(1).loss = 0.5F;
    tree.node(2).loss = 3.0F;
    tree.node(3).loss = 0.5F;
    FakeEmbedder emb(2);
    FakeLLM llm({"d1", "d2", "d3", "d4", "d5", "d6"});

    const maintain::MaintainResult res =
        maintain::maintain_subtree(tree, emb, llm, maintain::MaintainOptions{}, 0, {});

    CHECK(res.regrouped, "|S| = 5 >= k_min must fire the deterministic regroup",
          "g4c-regroup");
    CHECK(!res.deferred, "the regroup must not defer (m = 5 <= 49 = cap²)", "g4c-regroup");
    CHECK(!res.flattened && !res.truncated && !res.restructure_needed,
          "no other flag may fire alongside the regroup", "g4c-regroup");

    // Uniform materialization UNDER C_k: P is untouched; C_k holds the two new
    // group nodes (creation order), each with its fresh draft.
    CHECK(tree.node(0).child_ids == std::vector<core::NodeId>({1, 2, 3}),
          "P's child set must be unchanged (no P-insertion on this path)", "g4c-p");
    CHECK(tree.node(2).child_ids == std::vector<core::NodeId>({11, 12}),
          "C_k's arity must be the group count 2 (<= 7)", "g4c-ck");
    CHECK(tree.node(11).child_ids == std::vector<core::NodeId>({4, 8}),
          "the first group node must fold {4,8}", "g4c-materialize");
    CHECK(tree.node(11).text == "d1", "the first group node must carry its draft",
          "g4c-materialize");
    CHECK(tree.node(12).child_ids == std::vector<core::NodeId>({5, 6, 7}),
          "the second group node must fold {5,6,7}", "g4c-materialize");
    CHECK(tree.node(12).text == "d2", "the second group node must carry its draft",
          "g4c-materialize");
    CHECK(tree.node(2).text == "d3", "C_k must carry its fresh draft", "g4c-materialize");
    CHECK(node_count(tree) == 13, "11 fixture nodes + 2 group nodes = 13",
          "g4c-materialize");

    CHECK(all_leaves_reachable(tree, 7), "all 7 leaves must be reachable from the root",
          "g4c-invariants");
    CHECK(no_orphan(tree), "no node may be orphaned", "g4c-invariants");
    CHECK(llm.call_count() == 3, "summarize group 11, group 12, then C_k = 3 calls",
          "g4c-calls");
}

// -----------------------------------------------------------------------------------
// G4d — the clustering-failure deferral (step 3): both clustering responses are
// unparseable, so cluster_children_llm uses its ONE internal retry and then throws
// std::runtime_error; maintain_subtree catches it and defers with the tree
// untouched — 2 LLM calls total, no structural change.
// -----------------------------------------------------------------------------------
void run_g4d_cluster_failure_caught() {
    core::Tree tree = make_g4_tree();
    core::compute_fidelity_loss(tree, 2);
    tree.node(1).loss = 0.5F;
    tree.node(2).loss = 3.0F;
    tree.node(3).loss = 0.5F;
    const TreeSnapshot before = snapshot_tree(tree, 9);
    FakeEmbedder emb(2);
    FakeLLM llm({"foo bar", "nonsense"});

    const maintain::MaintainResult res =
        maintain::maintain_subtree(tree, emb, llm, maintain::MaintainOptions{}, 0, {});

    CHECK(res.deferred,
          "a malformed clustering response after the retry must defer", "g4d-defer");
    CHECK(!res.regrouped && !res.flattened && !res.truncated && !res.restructure_needed,
          "no other flag may fire alongside the deferral", "g4d-defer");
    CHECK(llm.call_count() == 2,
          "one initial clustering call plus one internal retry", "g4d-calls");
    CHECK(snapshot_equal(before, snapshot_tree(tree, 9)),
          "the failed regroup must leave the arena's shape and texts untouched",
          "g4d-unchanged");
    CHECK(throws_out_of_range([&] { (void)tree.node(9); }),
          "the arena must not grow past the 9 fixture nodes", "g4d-unchanged");
}

// -----------------------------------------------------------------------------------
// G4e — the no-change short-circuits (step 3): a cluster response that either
// holds ALL of S in ONE group or splits S into all singletons regroups nothing —
// the result is the EMPTY outcome (no flags at all) with the tree untouched and
// exactly one LLM call (the clustering call itself).
// -----------------------------------------------------------------------------------
void run_g4e_no_change_short_circuits() {
    // (i) One group holding every member: the children already form one coherent
    // block — re-materializing would reproduce C_k.
    {
        core::Tree tree = make_g4_tree();
        core::compute_fidelity_loss(tree, 2);
        tree.node(1).loss = 0.5F;
        tree.node(2).loss = 3.0F;
        tree.node(3).loss = 0.5F;
        const TreeSnapshot before = snapshot_tree(tree, 9);
        FakeEmbedder emb(2);
        FakeLLM llm({"Group 1: 4; 5; 6\n"});

        const maintain::MaintainResult res =
            maintain::maintain_subtree(tree, emb, llm, maintain::MaintainOptions{}, 0, {});

        CHECK(all_flags_false(res),
              "one group holding all of S must short-circuit to the empty outcome",
              "g4e-one-group");
        CHECK(llm.call_count() == 1, "only the clustering call may happen",
              "g4e-one-group");
        CHECK(snapshot_equal(before, snapshot_tree(tree, 9)),
              "the short-circuit must leave the arena untouched", "g4e-one-group");
    }

    // (ii) All singletons: nothing to regroup.
    {
        core::Tree tree = make_g4_tree();
        core::compute_fidelity_loss(tree, 2);
        tree.node(1).loss = 0.5F;
        tree.node(2).loss = 3.0F;
        tree.node(3).loss = 0.5F;
        const TreeSnapshot before = snapshot_tree(tree, 9);
        FakeEmbedder emb(2);
        FakeLLM llm({"Group 1: 4\nGroup 2: 5\nGroup 3: 6\n"});

        const maintain::MaintainResult res =
            maintain::maintain_subtree(tree, emb, llm, maintain::MaintainOptions{}, 0, {});

        CHECK(all_flags_false(res),
              "all-singleton clusters must short-circuit to the empty outcome",
              "g4e-singletons");
        CHECK(llm.call_count() == 1, "only the clustering call may happen",
              "g4e-singletons");
        CHECK(snapshot_equal(before, snapshot_tree(tree, 9)),
              "the short-circuit must leave the arena untouched", "g4e-singletons");
    }
}

// -----------------------------------------------------------------------------------
// G4f — the LLM-path P-capacity gate (step 3, |S| < k_min): C2's FOUR children
// route to the LLM clustering; the scripted 2-group cluster (both non-singleton)
// would append ONE new sibling of C2 under P — pushing P from 7 to 8 children —
// so the gate defers BEFORE any mutation: the arena is byte-identical and only
// the clustering call happens.
// -----------------------------------------------------------------------------------
void run_llm_path_p_gate() {
    core::Tree tree = make_llm_p_gate_tree();
    core::compute_fidelity_loss(tree, 2);
    // The step-3 gate reads stored child losses BEFORE any summarize; with the
    // sibling losses 0.5/3.0/0.5/0.5 the median is 0.5 (threshold 1.5) and C2 is
    // the ONLY loss anomaly.
    tree.node(1).loss = 0.5F;
    tree.node(2).loss = 3.0F;
    tree.node(3).loss = 0.5F;
    tree.node(4).loss = 0.5F;
    const TreeSnapshot before = snapshot_tree(tree, 15);
    FakeEmbedder emb(2);
    FakeLLM llm({"Group 1: 8; 9\nGroup 2: 10; 11\n"});

    const maintain::MaintainResult res =
        maintain::maintain_subtree(tree, emb, llm, maintain::MaintainOptions{}, 0, {});

    CHECK(res.deferred,
          "a 2-group cluster at an at-cap P must defer (P would reach 8 children)",
          "g4f-defer");
    CHECK(!res.regrouped && !res.flattened && !res.truncated && !res.restructure_needed,
          "no other flag may fire alongside the deferral", "g4f-defer");
    CHECK(llm.call_count() == 1, "only the clustering call may happen", "g4f-calls");
    CHECK(snapshot_equal(before, snapshot_tree(tree, 15)),
          "the deferred pass must leave the arena's shape and texts untouched",
          "g4f-unchanged");
    CHECK(throws_out_of_range([&] { (void)tree.node(15); }),
          "the arena must not grow past the 15 fixture nodes", "g4f-unchanged");
}

// -----------------------------------------------------------------------------------
// G6 — maintenance_sweep end-to-end with flag percolation (ADR-0006 §3): C2's RC2
// floor is 1.5 × median of its leaves' (zero) fidelity norms = 0, so no draft can
// ever land strictly below it and BOTH attempts fail; the sweep flags C2, and P —
// which gates ON by its own loss — regroups C2's children on the SAME pass: the new
// node N (child of P) and the re-purposed C2 get freshly summarized bottom-up, then
// P. With the low calibration every summary draft is in-budget, so each attempt is
// exactly ONE LLM call: 2 RC2 + clustering + N + C2 + P = 6 calls.
// -----------------------------------------------------------------------------------
void run_g6_sweep_flag_percolation() {
    core::Tree tree = make_g6_tree();
    core::compute_fidelity_loss(tree, 2);  // fid(C2)=[-.2,.2], fid(P)=[-.1,.1], fid(C1)=0
    core::compute_subtree_depths(tree);
    FakeEmbedder emb(2);
    // Fixture-text overrides (the DP reads stored own_embeddings; these make the
    // intent explicit even though only the drafts are ever embedded during the run).
    emb.overrides["P"] = {0.6F, 0.4F};
    emb.overrides["C1"] = {0.5F, 0.5F};
    emb.overrides["C2"] = {0.7F, 0.3F};
    emb.overrides["leaf3"] = {1.0F, 0.0F};
    emb.overrides["leaf4"] = {0.0F, 1.0F};
    emb.overrides["leaf5"] = {1.0F, 0.0F};
    emb.overrides["leaf6"] = {0.0F, 1.0F};
    emb.overrides["leaf7"] = {0.5F, 0.5F};
    // Draft overrides: the RC2 drafts must fail (they embed away from the leaf
    // centroid) and the accepted drafts embed to the members' mean so the
    // materialized nodes keep their hand-computed embeddings.
    emb.overrides["bad1"] = {-1.0F, -1.0F};
    emb.overrides["bad2"] = {-1.0F, -1.0F};
    emb.overrides["Nd"] = {0.5F, 0.5F};
    emb.overrides["C2d"] = {0.5F, 0.5F};
    emb.overrides["Pd"] = {0.5F, 0.5F};
    FakeLLM llm({"bad1", "bad2", "Group 1: 3; 4\nGroup 2: 5; 6\n", "Nd", "C2d", "Pd"});

    const core::Calibration cal{.beta = 1.0F, .tau = 0.5F, .loss_baseline = 0.01F,
                                .fidelity_baseline = 0.01F};
    maintain::maintenance_sweep(tree, emb, llm, maintain::MaintainOptions{}, cal);

    // Call sequence: C2's two RC2 drafts, the regroup's clustering, then the
    // bottom-up summarize of N, C2, P — exactly 6 calls.
    CHECK(llm.call_count() == 6, "the sweep must make exactly 6 calls", "g6-calls");
    CHECK(llm.remaining() == 0, "every script entry must be consumed", "g6-calls");
    const auto req = llm.requests();
    CHECK(contains(req[0][1].content, "leaf3") && contains(req[0][1].content, "leaf4"),
          "call 1 must be C2's FIRST RC2 summarize (its children in the prompt)",
          "g6-calls");
    CHECK(contains(req[1][1].content, "leaf3") && contains(req[1][1].content, "leaf4"),
          "call 2 must be C2's SECOND RC2 summarize", "g6-calls");
    CHECK(contains(req[2][1].content, "Child 1: 3: leaf3") &&
              contains(req[2][1].content, "Child 2: 4: leaf4") &&
              contains(req[2][1].content, "Child 3: 5: leaf5") &&
              contains(req[2][1].content, "Child 4: 6: leaf6"),
          "call 3 must be the regroup's clustering prompt, one labeled line per member",
          "g6-calls");
    CHECK(contains(req[2][0].content, "at most 7") &&
              contains(req[2][0].content, "exactly one group"),
          "the clustering prompt must carry the 7-per-group cap and the "
          "single-assignment rule",
          "g6-calls");
    CHECK(contains(req[3][1].content, "leaf5"),
          "call 4 must summarize the NEW group node N (members 5,6)", "g6-calls");
    CHECK(contains(req[4][1].content, "leaf3"),
          "call 5 must summarize the re-purposed C2 (members 3,4)", "g6-calls");
    CHECK(contains(req[5][1].content, "Nd") && contains(req[5][1].content, "C2d"),
          "call 6 must summarize P with the freshly rewritten children (bottom-up)",
          "g6-calls");

    // The regroup's materialization: N(8) is a child of P holding {5,6} with the
    // members' mean embedding; C2 is re-purposed to {3,4}.
    CHECK(tree.node(0).child_ids == std::vector<core::NodeId>({1, 2, 8}),
          "P must adopt the new group node N as a sibling of C2", "g6-materialize");
    CHECK(tree.node(8).child_ids == std::vector<core::NodeId>({5, 6}),
          "N must hold the second non-singleton group {5,6}", "g6-materialize");
    CHECK(tree.node(8).text == "Nd", "N must carry its freshly rewritten draft",
          "g6-materialize");
    CHECK(emb_approx(tree.node(8).own_embedding, make_emb({0.5F, 0.5F})),
          "N's embedding must be the re-embed of its accepted draft", "g6-materialize");
    CHECK(tree.node(2).child_ids == std::vector<core::NodeId>({3, 4}),
          "C2 must be re-purposed with the first non-singleton group {3,4}",
          "g6-materialize");
    CHECK(tree.node(2).text == "C2d", "C2 must carry its freshly rewritten draft",
          "g6-materialize");
    CHECK(tree.node(0).text == "Pd", "P must carry its freshly rewritten draft",
          "g6-materialize");

    // The post-sweep arena must stay DP-consistent (the final summarize recomputed
    // the whole tree; an independent recompute must not throw).
    CHECK(!throws_logic_error([&] { core::compute_fidelity_loss(tree, 2); }),
          "the swept arena must stay DP-consistent", "g6-dp");
}

// -----------------------------------------------------------------------------------
// G6b — the gate-skip: with both baselines astronomically high NO internal node
// gates ON and no child is flagged, so the sweep walks the whole tree and calls the
// LLM zero times, leaving the arena untouched.
// -----------------------------------------------------------------------------------
void run_g6b_gate_skips_sweep() {
    core::Tree tree = make_g6_tree();
    core::compute_fidelity_loss(tree, 2);
    core::compute_subtree_depths(tree);
    const TreeSnapshot before = snapshot_tree(tree, 8);
    FakeEmbedder emb(2);
    FakeLLM llm({});

    const core::Calibration cal{.beta = 1.0F, .tau = 0.5F, .loss_baseline = 1e9F,
                                .fidelity_baseline = 1e9F};
    maintain::maintenance_sweep(tree, emb, llm, maintain::MaintainOptions{}, cal);

    CHECK(llm.call_count() == 0, "no node may gate ON with 1e9 baselines", "g6b-gate");
    CHECK(snapshot_equal(before, snapshot_tree(tree, 8)),
          "a fully skipped sweep must leave the arena untouched", "g6b-unchanged");
    CHECK(throws_out_of_range([&] { (void)tree.node(8); }),
          "the arena must not grow past the 8 fixture nodes", "g6b-unchanged");
}

// -----------------------------------------------------------------------------------
// G6c — the flag overrides the gate within ONE sweep: with
// fidelity_baseline = 0.1 only C2 gates ON (0.2828 > 2·0.1 = 0.2); P (0.1414 < 0.2)
// and C1 (0) do NOT. C2's RC2 fails and flags C2; P is still processed because a
// child is flagged — the ONLY way P can be visited — and the regroup runs exactly as
// in G6. Proved by asserting the new node exists and P.text == "Pd".
// -----------------------------------------------------------------------------------
void run_g6c_flag_overrides_gate() {
    core::Tree tree = make_g6_tree();
    core::compute_fidelity_loss(tree, 2);
    core::compute_subtree_depths(tree);
    FakeEmbedder emb(2);
    emb.overrides["bad1"] = {-1.0F, -1.0F};
    emb.overrides["bad2"] = {-1.0F, -1.0F};
    emb.overrides["Nd"] = {0.5F, 0.5F};
    emb.overrides["C2d"] = {0.5F, 0.5F};
    emb.overrides["Pd"] = {0.5F, 0.5F};
    FakeLLM llm({"bad1", "bad2", "Group 1: 3; 4\nGroup 2: 5; 6\n", "Nd", "C2d", "Pd"});

    const core::Calibration cal{.beta = 1.0F, .tau = 0.5F, .loss_baseline = 1e9F,
                                .fidelity_baseline = 0.1F};
    maintain::maintenance_sweep(tree, emb, llm, maintain::MaintainOptions{}, cal);

    // Same 6-call sequence as G6: C2's RC2 (gate ON), then P's regroup (flag).
    CHECK(llm.call_count() == 6, "the sweep must make exactly 6 calls", "g6c-calls");
    const auto req = llm.requests();
    CHECK(contains(req[0][1].content, "leaf3"),
          "call 1 must still be C2's FIRST RC2 summarize", "g6c-calls");
    CHECK(contains(req[2][1].content, "Child 1: 3: leaf3"),
          "call 3 must still be the regroup's clustering prompt", "g6c-calls");
    CHECK(contains(req[5][1].content, "Nd") && contains(req[5][1].content, "C2d"),
          "call 6 must still be P's summarize", "g6c-calls");

    // P fails the gate (0.1414 < 0.2) yet is visited: the child flag overrides it.
    CHECK(tree.node(0).child_ids == std::vector<core::NodeId>({1, 2, 8}),
          "the flagged-child path must materialize N under P", "g6c-flag");
    CHECK(tree.node(8).child_ids == std::vector<core::NodeId>({5, 6}),
          "N must hold the second non-singleton group {5,6}", "g6c-flag");
    CHECK(tree.node(2).child_ids == std::vector<core::NodeId>({3, 4}),
          "C2 must be re-purposed with the first non-singleton group {3,4}",
          "g6c-flag");
    CHECK(tree.node(0).text == "Pd",
          "P must be summarized — the only way it is visited is via the child flag",
          "g6c-flag");

    // The post-sweep arena must stay DP-consistent.
    CHECK(!throws_logic_error([&] { core::compute_fidelity_loss(tree, 2); }),
          "the swept arena must stay DP-consistent", "g6c-dp");
}

}  // namespace

int main() {
    // PART 2 (regroup + sweep) appends below: groups G4/G4b/G4c/G4d/G4e/G6 register
    // their run_* calls here, in this same file.
    run_g1_needs_maintenance_gate();
    run_needs_maintenance_arity_leg();
    run_g2_depth_anomaly_flatten();
    run_g2b_flatten_skipped();
    run_flatten_gate();
    run_g3_arity_regrouped();
    run_step2_merge_loop();
    run_step2_repack_stuck_shape();
    run_step2_infeasible_deferred();
    run_g5_rc2_floor_both_fail();
    run_g5b_truncation_counts_as_failure();
    run_g5c_success_in_one_call();
    run_g7_guards();
    run_g4_rc3_regroup_mechanics();
    run_g4b_flag_triggers_regroup();
    run_g4c_kmin_regrouped();
    run_g4d_cluster_failure_caught();
    run_g4e_no_change_short_circuits();
    run_llm_path_p_gate();
    run_g6_sweep_flag_percolation();
    run_g6b_gate_skips_sweep();
    run_g6c_flag_overrides_gate();

    if (g_failures == 0) {
        std::printf("tree-rag-maintain-maintain-subtree-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "tree-rag-maintain-maintain-subtree-test: %d CHECK(S) FAILED\n",
                 g_failures);
    return EXIT_FAILURE;
}
