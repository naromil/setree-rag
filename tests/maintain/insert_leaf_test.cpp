// insert_leaf tests (slice 4b) — the deterministic leaf-insertion maintenance surface.
//
// Zero-dependency assert harness (mirrors tests/core/main.cpp and
// tests/store/sqlite_tree_store_test.cpp): CHECK macro + main returning failure.
// A FakeEmbedder (map overrides + deterministic hash-seeded fallback, mirroring the
// tests/core embedder test-double pattern) supplies controlled embedding coordinates
// so the P2/D1/S1 greedy descent is deterministic; a NoopTreeStore stands in wherever
// persistence is not under test, and the persistence case drives the REAL
// SqliteTreeStore on a temp file (save happens inside insert_leaf, R2-a).

#include <unistd.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tree_rag/core/embedder.hpp"
#include "tree_rag/core/embedding.hpp"
#include "tree_rag/core/fidelity.hpp"
#include "tree_rag/core/tree.hpp"
#include "tree_rag/core/tree_node.hpp"
#include "tree_rag/core/tree_store.hpp"
#include "tree_rag/maintain/insert_leaf.hpp"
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
// would flatten every S1 comparison).
class FakeEmbedder : public core::Embedder {
   public:
    explicit FakeEmbedder(std::size_t dim) : dim_(dim) {}

    std::size_t dim() const override { return dim_; }

    std::vector<float> embed(std::string_view text) const override {
        ++embed_count_;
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

    std::size_t embed_count() const { return embed_count_; }

    // text -> exact embedding. An override MAY return a wrong-size vector; that is the
    // embedder-contract corruption the fail-fast tests rely on.
    std::map<std::string, std::vector<float>> overrides;

   private:
    std::size_t dim_;
    mutable std::size_t embed_count_{0};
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
// tests/store/sqlite_tree_store_test.cpp).
struct TempDb {
    std::filesystem::path path;
    TempDb() {
        const std::string name =
            "tree_rag_insert_leaf_test_" +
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

bool contains_id(const std::vector<core::NodeId>& ids, core::NodeId id) {
    for (const core::NodeId i : ids) {
        if (i == id) {
            return true;
        }
    }
    return false;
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
// arena's only leaves are the inserted leaves, so this proves every inserted
// leaf is reachable and no other leaf exists).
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

// The what() of the std::invalid_argument `fn` throws, or "" when it throws
// nothing (any OTHER exception type propagates — a wrong-type throw is a loud
// test failure).
std::string invalid_argument_message(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::invalid_argument& e) {
        return std::string(e.what());
    }
    return "";
}

// -----------------------------------------------------------------------------------
// Test fixtures
// -----------------------------------------------------------------------------------

// A canonical 8-node tree (run compute_fidelity_loss to fill fidelity/loss):
//   root(0, emb {0,0}) -> A(1, {-10,0}) -> a1(2,{-9,0}), a2(3,{-11,0})
//                         B(4, {10,0})  -> b1(5,{9,0}), b2(6,{11,0}), b3(7,{10,2})
core::Tree make_three_branch_tree() {
    core::Tree t;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(root));

    // A-subtree clusters around {-10, 0}.
    core::Node a;
    a.text = "A";
    a.is_leaf = false;
    a.own_embedding = make_emb({-10.0F, 0.0F});
    t.add_node(std::move(a));
    core::Node a1;
    a1.text = "a1";
    a1.is_leaf = true;
    a1.own_embedding = make_emb({-9.0F, 0.0F});
    t.add_node(std::move(a1));
    core::Node a2;
    a2.text = "a2";
    a2.is_leaf = true;
    a2.own_embedding = make_emb({-11.0F, 0.0F});
    t.add_node(std::move(a2));

    // B-subtree clusters around {10, 0}.
    core::Node b;
    b.text = "B";
    b.is_leaf = false;
    b.own_embedding = make_emb({10.0F, 0.0F});
    t.add_node(std::move(b));
    core::Node b1;
    b1.text = "b1";
    b1.is_leaf = true;
    b1.own_embedding = make_emb({9.0F, 0.0F});
    t.add_node(std::move(b1));
    core::Node b2;
    b2.text = "b2";
    b2.is_leaf = true;
    b2.own_embedding = make_emb({11.0F, 0.0F});
    t.add_node(std::move(b2));
    core::Node b3;
    b3.text = "b3";
    b3.is_leaf = true;
    b3.own_embedding = make_emb({10.0F, 2.0F});
    t.add_node(std::move(b3));

    t.node(0).child_ids = {1, 4};
    t.node(1).child_ids = {2, 3};
    t.node(4).child_ids = {5, 6, 7};

    t.set_root(0);
    return t;
}

// -----------------------------------------------------------------------------------
// (1) Empty-tree first insert (E2/Bbb): creates an internal root whose birth
// embedding equals the leaf's; fidelity(root)/loss(root) stay ~0; affected_path {root}.
// -----------------------------------------------------------------------------------
void run_empty_tree_first_insert() {
    core::Tree tree;
    FakeEmbedder emb(3);
    emb.overrides["alice fact"] = {1.0F, 2.0F, 3.0F};
    NoopTreeStore store;

    const maintain::InsertResult res = maintain::insert_leaf(tree, emb, store, "alice fact");

    CHECK(!tree.empty(), "first insert must leave a non-empty tree", "empty-first");
    CHECK(node_count(tree) == 2, "first insert must produce root + one leaf", "empty-first");
    const core::NodeId root = tree.root();
    CHECK(!tree.node(root).is_leaf, "first insert must create an internal root", "empty-first");
    CHECK(res.new_node != root, "new leaf must be distinct from the root", "empty-first");
    CHECK(tree.node(res.new_node).is_leaf, "new_node must be a leaf", "empty-first");
    CHECK(tree.node(root).child_ids.size() == 1 && tree.node(root).child_ids[0] == res.new_node,
          "the root must have exactly one leaf child", "empty-first");
    CHECK(emb_approx(tree.node(root).own_embedding, tree.node(res.new_node).own_embedding),
          "root birth embedding must equal the first leaf's embedding", "empty-first");
    CHECK(floats_approx(tree.node(root).fidelity, {0.0F, 0.0F, 0.0F}),
          "root fidelity must be ~0 (single identical child)", "empty-first");
    CHECK(std::fabs(tree.node(root).loss) <= kTol,
          "root loss must be ~0 (single identical child)", "empty-first");
    CHECK(floats_approx(tree.node(res.new_node).fidelity, {0.0F, 0.0F, 0.0F}) &&
              tree.node(res.new_node).loss == 0.0F,
          "the new leaf must carry zero fidelity/loss", "empty-first");
    CHECK(res.affected_path.size() == 1 && res.affected_path[0] == root,
          "first-insert affected_path must be {root}", "empty-first");
}

// -----------------------------------------------------------------------------------
// (2) Second insert lands under root too (root is the sole internal frame; an
// all-leaf-children parent has no child to descend into, so it accepts). Root's
// fidelity/loss now reflect the two leaves — verified per the ADR-0003 recurrence.
// -----------------------------------------------------------------------------------
void run_second_insert_under_root() {
    core::Tree tree;
    FakeEmbedder emb(3);
    emb.overrides["first fact"] = {1.0F, 2.0F, 3.0F};
    emb.overrides["second fact"] = {4.0F, 5.0F, 6.0F};
    NoopTreeStore store;

    const maintain::InsertResult first = maintain::insert_leaf(tree, emb, store, "first fact");
    const core::NodeId root = tree.root();
    CHECK(first.affected_path.size() == 1 && first.affected_path[0] == root,
          "first insert must report {root} affected", "second");
    const core::NodeId leaf1 = first.new_node;

    const maintain::InsertResult second = maintain::insert_leaf(tree, emb, store, "second fact");
    const core::NodeId leaf2 = second.new_node;
    CHECK(second.affected_path == std::vector<core::NodeId>{root},
          "all-leaf root has no child to descend into: affected_path must be {root}", "second");

    CHECK(tree.node(root).child_ids.size() == 2,
          "root must now hold two leaf children", "second");
    CHECK(contains_id(tree.node(root).child_ids, leaf1) &&
              contains_id(tree.node(root).child_ids, leaf2),
          "the two leaves must be siblings under the root", "second");
    CHECK(leaf1 != leaf2, "each insert must create a distinct leaf", "second");

    // Recurrence: fidelity(root) = mean(emb(leaf1), emb(leaf2)) − emb(root);
    //   emb(root) is the birth embedding {1,2,3}, leaves are 0/0.
    CHECK(floats_approx(tree.node(root).fidelity, {1.5F, 1.5F, 1.5F}),
          "root fidelity must be the 2-leaf centroid minus the birth embedding",
          "second");
    const float expected_loss = std::sqrt(1.5F * 1.5F * 3.0F);
    CHECK(std::fabs(tree.node(root).loss - expected_loss) <= kTol,
          "root loss must equal ||fidelity|| with two identical-weight leaves", "second");
}

// -----------------------------------------------------------------------------------
// (3) Deterministic descent (D1/S1). A fact near the b-cluster descends root -> B and
// reports affected_path {B, root}; a broad fact (near the root's own embedding, far
// from both clusters) must NOT strictly lower any child cost, so it accepts at root
// and reports affected_path {root}. Expectations hand-computed from the recurrence.
// -----------------------------------------------------------------------------------
void run_descent_into_b_subtree() {
    core::Tree tree = make_three_branch_tree();
    core::compute_fidelity_loss(tree, 2);  // canonical state (as in production)
    FakeEmbedder emb(2);
    emb.overrides["cluster-b fact"] = {10.0F, 0.0F};
    NoopTreeStore store;

    const maintain::InsertResult res = maintain::insert_leaf(tree, emb, store, "cluster-b fact");

    const core::NodeId root = tree.root();
    const core::NodeId B = 4;
    const core::NodeId leaf_id = res.new_node;
    CHECK(node_count(tree) == 9, "insert must add exactly one node", "descent-b");
    CHECK(contains_id(tree.node(B).child_ids, leaf_id),
          "the b-cluster fact must attach as a child of B", "descent-b");
    CHECK(res.affected_path.size() == 2 && res.affected_path[0] == B &&
              res.affected_path[1] == root,
          "affected_path must be {B, root}", "descent-b");

    // B absorbs the {10,0} leaf: mean over {b1,b2,b3,leaf} = {10,0.5}.
    CHECK(floats_approx(tree.node(B).fidelity, {0.0F, 0.5F}),
          "B's fidelity must be {0, 0.5} after absorbing the leaf", "descent-b");
    CHECK(std::fabs(tree.node(B).loss - 0.5F) <= kTol,
          "B's loss must be 0.5 (mean child loss is 0)", "descent-b");

    // Root sees A (0/0) and B ({0,0.5}): fidelity {0,0.25}, loss 0.25 + mean(0,0.5).
    CHECK(floats_approx(tree.node(root).fidelity, {0.0F, 0.25F}),
          "root's fidelity must be {0, 0.25} after B's update", "descent-b");
    CHECK(std::fabs(tree.node(root).loss - 0.5F) <= kTol,
          "root's loss must be 0.5 = child-loss mean 0.25 + ||fidelity|| 0.25",
          "descent-b");
    CHECK(std::fabs(tree.node(leaf_id).loss) <= kTol &&
              floats_approx(tree.node(leaf_id).fidelity, {0.0F, 0.0F}),
          "the new leaf must be 0/0", "descent-b");

    // Siblings untouched: leaves stay 0/0.
    for (const core::NodeId off_path : {core::NodeId(2), core::NodeId(3), core::NodeId(5),
                                        core::NodeId(6), core::NodeId(7)}) {
        CHECK(tree.node(off_path).loss == 0.0F &&
                  floats_approx(tree.node(off_path).fidelity, {0.0F, 0.0F}),
              "off-path leaves must stay zero-fidelity", "descent-b");
    }
}

void run_broad_fact_attaches_at_root() {
    core::Tree tree = make_three_branch_tree();
    core::compute_fidelity_loss(tree, 2);
    FakeEmbedder emb(2);
    // Near the root's own {0,0} embedding and far from the A/B clusters: descending
    // would raise that child's fidelity more than attaching at the root would, so the
    // strict S1 comparison makes the root the accepting frame.
    emb.overrides["broad recurring fact"] = {2.0F, 0.0F};
    NoopTreeStore store;

    const maintain::InsertResult res = maintain::insert_leaf(tree, emb, store, "broad recurring fact");

    const core::NodeId root = tree.root();
    CHECK(res.new_node != root, "new leaf must be distinct from the root", "broad");
    CHECK(contains_id(tree.node(root).child_ids, res.new_node),
          "a broad fact must attach directly under the root", "broad");
    CHECK(res.affected_path == std::vector<core::NodeId>{root},
          "broad-fact affected_path must be {root}", "broad");
    CHECK(res.affected_path.size() == 1, "only the root's fidelity changed", "broad");
}

// -----------------------------------------------------------------------------------
// (4) DP correctness: whatever insert_leaf's propagation leaves, the canonical
// whole-tree DP (core::compute_fidelity_loss) must reproduce node-for-node, so the
// stored state and the canonical recurrence can never diverge.
// -----------------------------------------------------------------------------------
void run_dp_propagation_matches_canonical() {
    core::Tree tree = make_three_branch_tree();
    core::compute_fidelity_loss(tree, 2);
    FakeEmbedder emb(2);
    emb.overrides["cluster-b fact"] = {10.0F, 0.0F};
    NoopTreeStore store;

    const maintain::InsertResult res = maintain::insert_leaf(tree, emb, store, "cluster-b fact");
    CHECK(node_count(tree) == 9, "insert must add exactly one node", "dp-match");

    // Ask the canonical full-tree recurrence to redo the whole arena from scratch;
    // every stored fidelity/loss must match what insert_leaf left.
    core::Tree recomputed = make_three_branch_tree();
    core::Node extra;
    extra.text = "cluster-b fact";
    extra.is_leaf = true;
    extra.own_embedding = make_emb({10.0F, 0.0F});
    extra.fidelity = std::vector<float>(2, 0.0F);
    extra.loss = 0.0F;
    recomputed.add_node(std::move(extra));  // id 8
    recomputed.node(0).child_ids = {1, 4};
    recomputed.node(1).child_ids = {2, 3};
    recomputed.node(4).child_ids = {5, 6, 7, 8};
    recomputed.set_root(0);
    core::compute_fidelity_loss(recomputed, 2);

    CHECK(node_count(recomputed) == node_count(tree),
          "independent recompute must match the arena size", "dp-match");
    const std::size_t n = node_count(tree);
    for (std::size_t i = 0; i < n; ++i) {
        const core::Node& a = tree.node(static_cast<core::NodeId>(i));
        const core::Node& b = recomputed.node(static_cast<core::NodeId>(i));
        CHECK(floats_approx(a.fidelity, b.fidelity),
              "insert_leaf's stored fidelity must equal the canonical DP",
              "dp-match");
        CHECK(std::fabs(a.loss - b.loss) <= kTol,
              "insert_leaf's stored loss must equal the canonical DP", "dp-match");
    }
    CHECK(floats_approx(tree.node(res.new_node).fidelity, {0.0F, 0.0F}) &&
              tree.node(res.new_node).loss == 0.0F,
          "the new leaf must be zero fidelity/loss after propagation", "dp-match");
}

// -----------------------------------------------------------------------------------
// (5) Persistence (R2-a): insert_leaf saves the mutated tree through the store; the
// reloaded tree via a fresh connection round-trips the new leaf, the updated child_ids
// and the recomputed fidelity/loss.
// -----------------------------------------------------------------------------------
void run_persistence_round_trip() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        core::Tree tree = make_three_branch_tree();
        store.save_tree(tree);  // initial (canonical) tree on disk
        core::compute_fidelity_loss(tree, 2);
        FakeEmbedder emb(2);
        emb.overrides["cluster-b fact"] = {10.0F, 0.0F};
        const maintain::InsertResult res = maintain::insert_leaf(tree, emb, store, "cluster-b fact");
        CHECK(tree.node(res.new_node).text == "cluster-b fact",
              "the new leaf's text must be the assertion", "persist");
        CHECK(contains_id(tree.node(4).child_ids, res.new_node),
              "B must include the new leaf as a child", "persist");
    }

    // Reopen the same db with a fresh connection and read the tree back.
    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(!loaded.empty(), "reloaded tree must be non-empty", "persist");
    CHECK(node_count(loaded) == 9, "reloaded tree must contain 9 nodes", "persist");

    const core::NodeId leaf = 8;  // arena id of the inserted leaf (added last)
    CHECK(loaded.node(leaf).text == "cluster-b fact",
          "reloaded tree must carry the inserted assertion text", "persist");
    CHECK(loaded.node(leaf).is_leaf, "reloaded assertion must be a leaf", "persist");
    CHECK(floats_approx(loaded.node(leaf).fidelity, {0.0F, 0.0F}) &&
              loaded.node(leaf).loss == 0.0F,
          "reloaded leaf must be zero fidelity/loss", "persist");

    CHECK(loaded.node(4).child_ids == std::vector<core::NodeId>({5, 6, 7, 8}),
          "reloaded B's child_ids must include the new leaf last", "persist");
    CHECK(loaded.node(0).child_ids == std::vector<core::NodeId>({1, 4}),
          "reloaded root's child_ids must be unchanged", "persist");

    // Recomputed fidelity/loss survive the round-trip.
    CHECK(floats_approx(loaded.node(4).fidelity, {0.0F, 0.5F}),
          "B's recomputed fidelity must round-trip", "persist");
    CHECK(std::fabs(loaded.node(4).loss - 0.5F) <= kTol,
          "B's recomputed loss must round-trip", "persist");
    CHECK(floats_approx(loaded.node(0).fidelity, {0.0F, 0.25F}),
          "root's recomputed fidelity must round-trip", "persist");
    CHECK(std::fabs(loaded.node(0).loss - 0.5F) <= kTol,
          "root's recomputed loss must round-trip", "persist");
}

// -----------------------------------------------------------------------------------
// (6) Fail fast: blank assertion -> invalid_argument; embedder dim corruption ->
// logic_error; a descent-path internal node with an unset own_embedding -> logic_error;
// a leaf root in a non-empty tree (malformed maintenance tree) -> logic_error.
// Rejected inserts must leave the tree untouched.
// -----------------------------------------------------------------------------------
void run_fail_fast() {
    // Blank / whitespace-only assertion is rejected before any embedding or mutation.
    {
        core::Tree tree;
        FakeEmbedder emb(2);
        NoopTreeStore store;
        bool threw = false;
        try {
            (void)maintain::insert_leaf(tree, emb, store, "   \t\n");
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw, "whitespace-only assertion must throw std::invalid_argument", "fail-fast");
        CHECK(tree.empty(), "rejected insert must not mutate the tree", "fail-fast");
    }
    {
        core::Tree tree;
        FakeEmbedder emb(2);
        NoopTreeStore store;
        bool threw = false;
        try {
            (void)maintain::insert_leaf(tree, emb, store, "");
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw, "empty assertion must throw std::invalid_argument", "fail-fast");
        CHECK(tree.empty(), "rejected insert must not mutate the tree", "fail-fast");
    }

    // embedder.dim() == 0 -> std::logic_error (would corrupt every dimension).
    {
        core::Tree tree;
        FakeEmbedder emb(0);
        NoopTreeStore store;
        bool threw = false;
        try {
            (void)maintain::insert_leaf(tree, emb, store, "any fact");
        } catch (const std::logic_error&) {
            threw = true;
        }
        CHECK(threw, "embedder.dim()==0 must throw std::logic_error", "fail-fast");
    }

    // Embedder returns a wrong-size vector -> std::logic_error, tree unmutated.
    {
        core::Tree tree = make_three_branch_tree();
        core::compute_fidelity_loss(tree, 2);
        FakeEmbedder emb(2);
        emb.overrides["wrong dim fact"] = {1.0F, 0.0F, 9.0F};  // size 3 != dim() 2
        NoopTreeStore store;
        bool threw = false;
        try {
            (void)maintain::insert_leaf(tree, emb, store, "wrong dim fact");
        } catch (const std::logic_error&) {
            threw = true;
        }
        CHECK(threw, "embed-dimension mismatch must throw std::logic_error", "fail-fast");
        CHECK(node_count(tree) == 8 && tree.node(4).child_ids.size() == 3,
              "rejected insert must leave the tree untouched", "fail-fast");
    }

    // An internal node on the descent path with an unset own_embedding -> logic_error.
    {
        core::Tree tree = make_three_branch_tree();
        core::compute_fidelity_loss(tree, 2);          // canonical, all embeddings set...
        tree.node(4).own_embedding = core::Embedding{};  // ...then corrupt B's embedding
        FakeEmbedder emb(2);
        emb.overrides["some fact"] = {0.5F, 0.5F};
        NoopTreeStore store;
        bool threw = false;
        try {
            (void)maintain::insert_leaf(tree, emb, store, "some fact");
        } catch (const std::logic_error&) {
            threw = true;
        }
        CHECK(threw, "descent-path node with unset own_embedding must throw std::logic_error",
              "fail-fast");
        CHECK(node_count(tree) == 8, "rejected insert must not add a node", "fail-fast");
    }

    // A non-empty tree whose root is a leaf is a malformed maintenance tree.
    {
        core::Tree tree;
        core::Node lone;
        lone.text = "sole assertion";
        lone.is_leaf = true;
        lone.own_embedding = make_emb({1.0F, 2.0F});
        tree.add_node(std::move(lone));  // id 0, a leaf root
        tree.set_root(0);
        FakeEmbedder emb(2);
        emb.overrides["another fact"] = {1.0F, 1.0F};
        NoopTreeStore store;
        bool threw = false;
        try {
            (void)maintain::insert_leaf(tree, emb, store, "another fact");
        } catch (const std::logic_error&) {
            threw = true;
        }
        CHECK(threw, "a leaf root in a non-empty tree must throw std::logic_error",
              "fail-fast");
        CHECK(node_count(tree) == 1, "rejected insert must not mutate the tree", "fail-fast");
    }
}

// -----------------------------------------------------------------------------------
// (7) Split at a full all-leaf frame (ADR-0004 §2b): 7 inserts fill the root to the
// default arity cap; the 8th insert finds the root FULL with no internal child, so
// insert_leaf folds the new leaf together with the root's two NEAREST children
// (squared-L2, ties -> lower id) under a NEW internal group node. The root drops the
// two folded children (order preserved) and appends the group: 7 -> 6 children.
// -----------------------------------------------------------------------------------
void run_split_at_full_leaf_frame() {
    core::Tree tree;
    FakeEmbedder emb(2);
    emb.overrides["f1"] = {0.0F, 0.0F};
    emb.overrides["f2"] = {1.0F, 0.0F};
    emb.overrides["f3"] = {2.0F, 0.0F};
    emb.overrides["f4"] = {3.0F, 0.0F};
    emb.overrides["f5"] = {4.0F, 0.0F};
    emb.overrides["f6"] = {5.0F, 0.0F};
    emb.overrides["f7"] = {6.0F, 0.0F};
    emb.overrides["f8"] = {3.5F, 0.0F};
    NoopTreeStore store;

    for (int i = 1; i <= 7; ++i) {
        (void)maintain::insert_leaf(tree, emb, store, "f" + std::to_string(i));
    }
    const core::NodeId root = tree.root();
    CHECK(tree.node(root).child_ids == std::vector<core::NodeId>({1, 2, 3, 4, 5, 6, 7}),
          "seven inserts must fill the root to the default arity cap", "split");
    CHECK(node_count(tree) == 8, "seven inserts must produce root + 7 leaves", "split");

    const maintain::InsertResult res = maintain::insert_leaf(tree, emb, store, "f8");

    // The new leaf is arena id 8; the group node is created after it (id 9).
    CHECK(res.new_node == 8, "the 8th leaf must be arena id 8", "split");
    CHECK(node_count(tree) == 10, "7 leaves + new leaf + group + root = 10 nodes", "split");
    CHECK(tree.node(root).child_ids == std::vector<core::NodeId>({1, 2, 3, 6, 7, 9}),
          "root must drop the two folded children and append the group (order preserved)",
          "split");
    CHECK(tree.node(root).child_ids.size() == 6,
          "root arity must be 6 after the split (7 - 2 folded + 1 group)", "split");

    const core::NodeId group = 9;
    CHECK(!tree.node(group).is_leaf, "the group node must be internal", "split");
    CHECK(tree.node(group).text.empty(), "the group node must carry an empty text", "split");
    CHECK(tree.node(group).child_ids == std::vector<core::NodeId>({4, 5, 8}),
          "the group must fold the two nearest children + the new leaf", "split");
    CHECK(emb_approx(tree.node(group).own_embedding, make_emb({3.5F, 0.0F})),
          "the group's birth embedding must be the component mean of its three children",
          "split");
    CHECK(tree.node(8).text == "f8" && tree.node(8).is_leaf,
          "the new leaf must carry the assertion text", "split");

    CHECK(res.affected_path == std::vector<core::NodeId>({group, root}),
          "affected_path must start with the group node and end at the root", "split");
    CHECK(all_leaves_reachable(tree, 8), "all 8 leaves must be reachable from the root",
          "split");
    CHECK(tree.node(root).subtree_depth == 2,
          "root's subtree depth must be 2 (root -> group -> leaves)", "split");
    CHECK(tree.node(group).subtree_depth == 1,
          "the group's subtree depth must be 1 (leaves below)", "split");
}

// -----------------------------------------------------------------------------------
// (8) Capacity-aware descent (ADR-0004 §2b): a FULL parent that still has an internal
// child never accepts — the descent is FORCED into the best internal child (no split,
// no breach). Root holds 7 children (one internal); the new leaf must attach under
// that internal child, leaving the root's arity at 7.
// -----------------------------------------------------------------------------------
void run_capacity_aware_descent() {
    core::Tree tree;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.0F, 0.0F});
    tree.add_node(std::move(root));  // id 0

    core::Node internal;
    internal.text = "sub";
    internal.is_leaf = false;
    internal.own_embedding = make_emb({10.0F, 0.0F});
    tree.add_node(std::move(internal));  // id 1

    for (int i = 2; i <= 7; ++i) {
        core::Node leaf;
        leaf.text = "far" + std::to_string(i);
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({static_cast<float>(100 + i), 0.0F});
        tree.add_node(std::move(leaf));
    }
    core::Node near1;
    near1.text = "near1";
    near1.is_leaf = true;
    near1.own_embedding = make_emb({9.0F, 0.0F});
    tree.add_node(std::move(near1));  // id 8
    core::Node near2;
    near2.text = "near2";
    near2.is_leaf = true;
    near2.own_embedding = make_emb({11.0F, 0.0F});
    tree.add_node(std::move(near2));  // id 9

    tree.node(0).child_ids = {1, 2, 3, 4, 5, 6, 7};
    tree.node(1).child_ids = {8, 9};
    tree.set_root(0);
    core::compute_fidelity_loss(tree, 2);

    FakeEmbedder emb(2);
    emb.overrides["new fact"] = {10.5F, 0.0F};
    NoopTreeStore store;

    const maintain::InsertResult res = maintain::insert_leaf(tree, emb, store, "new fact");

    CHECK(res.new_node == 10, "the new leaf must be arena id 10", "cap-desc");
    CHECK(node_count(tree) == 11, "10 existing nodes + 1 leaf = 11 nodes", "cap-desc");
    CHECK(tree.node(1).child_ids == std::vector<core::NodeId>({8, 9, 10}),
          "the full root must force descent into its internal child", "cap-desc");
    CHECK(tree.node(0).child_ids == std::vector<core::NodeId>({1, 2, 3, 4, 5, 6, 7}),
          "the root's arity must stay 7 (no split, no breach)", "cap-desc");
    CHECK(res.affected_path == std::vector<core::NodeId>({1, 0}),
          "affected_path must be {internal child, root}", "cap-desc");
    CHECK(tree.node(0).subtree_depth == 2 && tree.node(1).subtree_depth == 1,
          "subtree depths must reflect the forced descent", "cap-desc");
}

// -----------------------------------------------------------------------------------
// (9) Split repairs a prior breach (ADR-0004 §2b): a hand-built root already holding
// 8 children (over the default cap) is repaired by the next capped insert — the split
// folds the two nearest children + the new leaf under a group node, dropping the root
// arity from 8 to 7.
// -----------------------------------------------------------------------------------
void run_split_repairs_prior_breach() {
    core::Tree tree;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.0F, 0.0F});
    tree.add_node(std::move(root));  // id 0

    for (int i = 1; i <= 8; ++i) {
        core::Node leaf;
        leaf.text = "b" + std::to_string(i);
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({static_cast<float>(i - 1), 0.0F});
        tree.add_node(std::move(leaf));
    }
    tree.node(0).child_ids = {1, 2, 3, 4, 5, 6, 7, 8};
    tree.set_root(0);
    core::compute_fidelity_loss(tree, 2);

    FakeEmbedder emb(2);
    emb.overrides["breach fix"] = {3.5F, 0.0F};
    NoopTreeStore store;

    const maintain::InsertResult res = maintain::insert_leaf(tree, emb, store, "breach fix");

    CHECK(res.new_node == 9, "the new leaf must be arena id 9", "breach");
    CHECK(node_count(tree) == 11, "8 leaves + new leaf + group + root = 11 nodes", "breach");
    CHECK(tree.node(0).child_ids == std::vector<core::NodeId>({1, 2, 3, 6, 7, 8, 10}),
          "the split must repair the root arity to 7 (8 - 2 folded + 1 group)", "breach");
    CHECK(tree.node(0).child_ids.size() == 7,
          "the repaired root must hold exactly 7 children", "breach");
    const core::NodeId group = 10;
    CHECK(!tree.node(group).is_leaf && tree.node(group).text.empty(),
          "the group node must be an internal node with empty text", "breach");
    CHECK(tree.node(group).child_ids == std::vector<core::NodeId>({4, 5, 9}),
          "the group must fold the two nearest children + the new leaf", "breach");
    CHECK(res.affected_path == std::vector<core::NodeId>({group, 0}),
          "affected_path must start with the group node", "breach");
    CHECK(tree.node(0).subtree_depth == 2,
          "the repaired root's subtree depth must be 2", "breach");
}

// -----------------------------------------------------------------------------------
// (10) Minimal split with arity_cap = 2: the 3rd insert into a 2-child root splits
// into a group node of exactly ONE folded child (m = min(2, cap − 1) = 1) + the new
// leaf — folding two would give a 3-child group and breach the cap. The two existing
// children are equidistant from the new leaf (d² = 0.25 each), so the tie breaks to
// the lower id (child 1). Pins the exact ids and child lists of the minimal split.
// -----------------------------------------------------------------------------------
void run_insert_arity_cap_two() {
    core::Tree tree;
    FakeEmbedder emb(2);
    emb.overrides["g1"] = {0.0F, 0.0F};
    emb.overrides["g2"] = {1.0F, 0.0F};
    emb.overrides["g3"] = {0.5F, 0.0F};
    NoopTreeStore store;
    maintain::InsertOptions opts;
    opts.arity_cap = 2;

    (void)maintain::insert_leaf(tree, emb, store, "g1", opts);
    (void)maintain::insert_leaf(tree, emb, store, "g2", opts);
    const maintain::InsertResult res = maintain::insert_leaf(tree, emb, store, "g3", opts);

    const core::NodeId root = tree.root();
    CHECK(res.new_node == 3, "the 3rd leaf must be arena id 3", "cap2");
    CHECK(node_count(tree) == 5, "root + 3 leaves + group = 5 nodes", "cap2");
    CHECK(tree.node(root).child_ids == std::vector<core::NodeId>({2, 4}),
          "the root must keep the far child (order preserved) and gain the group "
          "node appended",
          "cap2");
    const core::NodeId group = 4;
    CHECK(!tree.node(group).is_leaf && tree.node(group).text.empty(),
          "the group node must be internal with empty text", "cap2");
    CHECK(tree.node(group).child_ids == std::vector<core::NodeId>({1, 3}),
          "the group must fold the single nearest child + the new leaf", "cap2");
    CHECK(emb_approx(tree.node(group).own_embedding, make_emb({0.25F, 0.0F})),
          "the group's birth embedding must be the mean of {nearest, new}", "cap2");
    CHECK(res.affected_path == std::vector<core::NodeId>({group, root}),
          "affected_path must be {group, root}", "cap2");
    CHECK(tree.node(root).subtree_depth == 2 && tree.node(group).subtree_depth == 1,
          "subtree depths must reflect the split", "cap2");
}

// -----------------------------------------------------------------------------------
// (11) arity_cap guards: a cap below 2 makes the split undefined (a full frame would
// hold a single child), so both 0 and 1 are rejected with std::invalid_argument and a
// pinned message, before any mutation.
// -----------------------------------------------------------------------------------
void run_insert_arity_cap_guards() {
    const std::string kExpected =
        "insert_leaf: options.arity_cap must be >= 2 (a cap of 1 makes the split "
        "undefined: a full frame would hold a single child)";

    {
        core::Tree tree;
        FakeEmbedder emb(2);
        NoopTreeStore store;
        maintain::InsertOptions opts;
        opts.arity_cap = 1;
        const std::string msg = invalid_argument_message([&] {
            (void)maintain::insert_leaf(tree, emb, store, "fact", opts);
        });
        CHECK(msg == kExpected,
              "arity_cap == 1 must throw invalid_argument with the pinned message",
              "cap-guard");
        CHECK(tree.empty(), "the arity_cap guard must fire before any mutation",
              "cap-guard");
    }
    {
        core::Tree tree;
        FakeEmbedder emb(2);
        NoopTreeStore store;
        maintain::InsertOptions opts;
        opts.arity_cap = 0;
        const std::string msg = invalid_argument_message([&] {
            (void)maintain::insert_leaf(tree, emb, store, "fact", opts);
        });
        CHECK(msg == kExpected,
              "arity_cap == 0 must throw invalid_argument with the pinned message",
              "cap-guard");
        CHECK(tree.empty(), "the arity_cap guard must fire before any mutation",
              "cap-guard");
    }
}

// -----------------------------------------------------------------------------------
// (12) Split persistence round-trip (R2-a): after a split, the mutated tree is saved
// through the REAL SqliteTreeStore; a fresh connection reloads the split shape — the
// group node, the repaired root child list, and the recomputed subtree depths all
// survive.
// -----------------------------------------------------------------------------------
void run_split_persistence_round_trip() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        core::Tree tree;
        FakeEmbedder emb(2);
        emb.overrides["f1"] = {0.0F, 0.0F};
        emb.overrides["f2"] = {1.0F, 0.0F};
        emb.overrides["f3"] = {2.0F, 0.0F};
        emb.overrides["f4"] = {3.0F, 0.0F};
        emb.overrides["f5"] = {4.0F, 0.0F};
        emb.overrides["f6"] = {5.0F, 0.0F};
        emb.overrides["f7"] = {6.0F, 0.0F};
        emb.overrides["f8"] = {3.5F, 0.0F};
        for (int i = 1; i <= 7; ++i) {
            (void)maintain::insert_leaf(tree, emb, store, "f" + std::to_string(i));
        }
        const maintain::InsertResult res = maintain::insert_leaf(tree, emb, store, "f8");
        CHECK(res.new_node == 8 && tree.node(9).child_ids.size() == 3,
              "the in-memory split must complete before the round-trip", "split-persist");
    }

    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(node_count(loaded) == 10, "reloaded tree must contain 10 nodes", "split-persist");
    CHECK(loaded.node(0).child_ids == std::vector<core::NodeId>({1, 2, 3, 6, 7, 9}),
          "reloaded root must keep the repaired child list", "split-persist");
    CHECK(!loaded.node(9).is_leaf && loaded.node(9).text.empty(),
          "reloaded group node must be internal with empty text", "split-persist");
    CHECK(loaded.node(9).child_ids == std::vector<core::NodeId>({4, 5, 8}),
          "reloaded group must keep its three children", "split-persist");
    CHECK(loaded.node(8).text == "f8" && loaded.node(8).is_leaf,
          "reloaded new leaf must carry the assertion text", "split-persist");
    CHECK(loaded.node(0).subtree_depth == 2 && loaded.node(9).subtree_depth == 1,
          "reloaded subtree depths must survive the round-trip", "split-persist");
}

}  // namespace

int main() {
    run_empty_tree_first_insert();
    run_second_insert_under_root();
    run_descent_into_b_subtree();
    run_broad_fact_attaches_at_root();
    run_dp_propagation_matches_canonical();
    run_persistence_round_trip();
    run_fail_fast();
    run_split_at_full_leaf_frame();
    run_capacity_aware_descent();
    run_split_repairs_prior_breach();
    run_insert_arity_cap_two();
    run_insert_arity_cap_guards();
    run_split_persistence_round_trip();

    if (g_failures == 0) {
        std::printf("tree-rag-maintain-insert-leaf-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "tree-rag-maintain-insert-leaf-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
