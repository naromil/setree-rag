// insert_leaf tests (slice 4b) — the deterministic leaf-insertion maintenance surface.
//
// Zero-dependency assert harness (mirrors tests/core/main.cpp and
// tests/store/sqlite_tree_store_test.cpp): CHECK macro + main returning failure.
// A FakeEmbedder (map overrides + deterministic hash-seeded fallback, mirroring the
// tests/core embedder test-double pattern) supplies controlled embedding coordinates
// so the global sibling placement rule is deterministic; a NoopTreeStore stands
// in wherever persistence is not under test, and the persistence case drives the
// REAL SqliteTreeStore on a temp file (save happens inside insert_leaf, R2-a).
// Insert places globally: scan every leaf for max cosine(new_emb, leaf.own_embedding)
// (tie → lowest leaf NodeId), find P = parent(best_leaf), attach as sibling under P
// — NOT level-by-level descent — insert never creates internal nodes (branch creation
// is maintenance's sole authority).

#include <unistd.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "setr/core/embedder.hpp"
#include "setr/core/embedding.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/core/tree_store.hpp"
#include "setr/maintain/insert_leaf.hpp"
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
    void save_tree(const core::Tree &) override {}
    core::Tree load_tree() const override {
        throw std::runtime_error("NoopTreeStore: load_tree unsupported in this test");
    }
};

// A unique temp DB path under the system temp dir; removed on destruction (mirrors
// tests/store/sqlite_tree_store_test.cpp).
struct TempDb {
    std::filesystem::path path;
    TempDb() {
        const std::string name = "setr_insert_leaf_test_" +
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

bool floats_approx(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) {
        // PERF 5: leaf fidelity is now empty (zero contribution) rather than a
        // d_emb zero vector. Treat empty vs all-zero as equal for backwards
        // compatibility with pre-existing expectations.
        auto is_all_zero = [](const std::vector<float> &v) {
            for (float x : v) {
                if (std::fabs(static_cast<double>(x)) > kTol) {
                    return false;
                }
            }
            return true;
        };
        if (a.empty() && is_all_zero(b)) {
            return true;
        }
        if (b.empty() && is_all_zero(a)) {
            return true;
        }
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])) > kTol) {
            return false;
        }
    }
    return true;
}

bool emb_approx(const core::Embedding &a, const core::Embedding &b) {
    return floats_approx(a.values, b.values);
}

bool contains_id(const std::vector<core::NodeId> &ids, core::NodeId id) {
    for (const core::NodeId i : ids) {
        if (i == id) {
            return true;
        }
    }
    return false;
}

// Number of nodes in the flat arena (Tree::size(), the dense count 0..N-1).
std::size_t node_count(const core::Tree &t) {
    return t.size();
}

// The set of nodes reachable from the root by child_id traversal.
std::vector<bool> reachable_from_root(const core::Tree &t) {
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
bool all_leaves_reachable(const core::Tree &t, std::size_t leaf_count) {
    const std::vector<bool> seen = reachable_from_root(t);
    std::size_t leaves_seen = 0;
    for (std::size_t i = 0; i < seen.size(); ++i) {
        if (seen[i] && t.node(static_cast<core::NodeId>(i)).is_leaf) {
            ++leaves_seen;
        }
    }
    return leaves_seen == leaf_count;
}

// node -> parent for every node reachable from the root (used to compare the two
// placement rules' outcomes; in a well-formed tree every node except the root has
// exactly one parent).
std::map<core::NodeId, core::NodeId> build_parent_map(const core::Tree &t) {
    std::map<core::NodeId, core::NodeId> parent_of;
    std::vector<core::NodeId> stack{t.root()};
    while (!stack.empty()) {
        const core::NodeId id = stack.back();
        stack.pop_back();
        for (const core::NodeId cid : t.node(id).child_ids) {
            parent_of.emplace(cid, id);
            stack.push_back(cid);
        }
    }
    return parent_of;
}

// Structural + numeric equality of two trees, node-by-node. Valid when both trees
// were produced by the same insert sequence, so arena ids align.
bool trees_identical(const core::Tree &a, const core::Tree &b) {
    if (a.size() != b.size() || a.root() != b.root()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        const core::Node &na = a.node(static_cast<core::NodeId>(i));
        const core::Node &nb = b.node(static_cast<core::NodeId>(i));
        if (na.is_leaf != nb.is_leaf || na.text != nb.text || na.child_ids != nb.child_ids ||
            na.subtree_depth != nb.subtree_depth ||
            !emb_approx(na.own_embedding, nb.own_embedding) ||
            !floats_approx(na.fidelity, nb.fidelity) || std::fabs(na.loss - nb.loss) > kTol) {
            return false;
        }
    }
    return true;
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

// A canonical 5-node cohesive tree (run compute_fidelity_loss to fill fidelity/loss):
//   root(0, emb {1, 0.05}) -> C1(1, {1,0}) -> l1(2, {1,0})
//                              C2(3, {1,0.1}) -> l2(4, {1,0.1})
// The two children's leaf embeddings are nearly identical ({1,0} and {1,0.1}), so a
// fact far from the cluster (e.g. {-1,0}) is anti-aligned with both — the global
// scan picks the least-bad leaf (max cosine -0.995 for {1,0.1}) → parent C2, a
// leaf-parent, and attaches as its sibling.
core::Tree make_cohesive_branch_tree() {
    core::Tree t;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({1.0F, 0.05F});
    t.add_node(std::move(root));

    core::Node c1;
    c1.text = "C1";
    c1.is_leaf = false;
    c1.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(c1));
    core::Node l1;
    l1.text = "l1";
    l1.is_leaf = true;
    l1.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(l1));

    core::Node c2;
    c2.text = "C2";
    c2.is_leaf = false;
    c2.own_embedding = make_emb({1.0F, 0.1F});
    t.add_node(std::move(c2));
    core::Node l2;
    l2.text = "l2";
    l2.is_leaf = true;
    l2.own_embedding = make_emb({1.0F, 0.1F});
    t.add_node(std::move(l2));

    t.node(0).child_ids = {1, 3};
    t.node(1).child_ids = {2};
    t.node(3).child_ids = {4};

    t.set_root(0);
    return t;
}

// A canonical 6-node two-group tree (run compute_fidelity_loss to fill
// fidelity/loss): two well-separated semantic groups, each under its own
// leaf-parent:
//   root(0, {0,0}) -> PA(1, {-10,0}) -> A1(2, {-9,0}), A2(3, {-11,0})
//                      PB(4, {10,0})  -> B1(5, {9,0})
// The descent rule must route A-like facts into PA and B-like facts into PB.
core::Tree make_two_group_tree() {
    core::Tree t;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(root));

    core::Node pa;
    pa.text = "PA";
    pa.is_leaf = false;
    pa.own_embedding = make_emb({-10.0F, 0.0F});
    t.add_node(std::move(pa));
    core::Node a1;
    a1.text = "A1";
    a1.is_leaf = true;
    a1.own_embedding = make_emb({-9.0F, 0.0F});
    t.add_node(std::move(a1));
    core::Node a2;
    a2.text = "A2";
    a2.is_leaf = true;
    a2.own_embedding = make_emb({-11.0F, 0.0F});
    t.add_node(std::move(a2));

    core::Node pb;
    pb.text = "PB";
    pb.is_leaf = false;
    pb.own_embedding = make_emb({10.0F, 0.0F});
    t.add_node(std::move(pb));
    core::Node b1;
    b1.text = "B1";
    b1.is_leaf = true;
    b1.own_embedding = make_emb({9.0F, 0.0F});
    t.add_node(std::move(b1));

    t.node(0).child_ids = {1, 4};
    t.node(1).child_ids = {2, 3};
    t.node(4).child_ids = {5};

    t.set_root(0);
    return t;
}

// -----------------------------------------------------------------------------------
// (1) Empty-tree first insert (E2/Bbb): creates an internal root whose birth
// embedding equals the leaf's; fidelity(root)/loss(root) carry the non-unit birth
// embedding's norm-drift (√14−1 ≈ 2.74); unit embeddings (production) keep zero at
// birth; affected_path {root}.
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
    CHECK(tree.node(root).text == "alice fact",
          "the birth root's text must be the first assertion's text (not empty)", "empty-first");
    CHECK(emb_approx(tree.node(root).own_embedding, tree.node(res.new_node).own_embedding),
          "root birth embedding must equal the first leaf's embedding", "empty-first");
    CHECK(floats_approx(tree.node(root).fidelity, {-0.7327F, -1.4655F, -2.1982F}),
          "root fidelity must be the norm-drift (1/√14−1)·{1,2,3} — unit embeddings "
          "(production) keep zero fidelity at birth",
          "empty-first");
    CHECK(std::fabs(tree.node(root).loss - 2.7417F) <= kTol,
          "root loss must be √14 − 1 (structural norm-drift; unit embeddings give zero)",
          "empty-first");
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

    CHECK(tree.node(root).child_ids.size() == 2, "root must now hold two leaf children", "second");
    CHECK(contains_id(tree.node(root).child_ids, leaf1) &&
              contains_id(tree.node(root).child_ids, leaf2),
          "the two leaves must be siblings under the root", "second");
    CHECK(leaf1 != leaf2, "each insert must create a distinct leaf", "second");

    // Recurrence: fidelity(root) = m̂(root) − emb(root), with m̂ the unit consensus
    //   of the children's (emb+fid): m = mean({1,2,3},{4,5,6}) = {2.5,3.5,4.5},
    //   ‖m‖ = √38.75 ≈ 6.2249, so m̂ = m/‖m‖.
    CHECK(floats_approx(tree.node(root).fidelity, {-0.5984F, -1.4377F, -2.2771F}),
          "root fidelity must be m̂ − emb(root) with m̂ the unit consensus", "second");
    const float expected_loss = 2.7587F;  // ‖fid‖; dispersion clamps to 0 (‖m‖ > 1)
    CHECK(std::fabs(tree.node(root).loss - expected_loss) <= kTol,
          "root loss must equal ‖fidelity‖ (dispersion clamps to 0 with ‖m‖ > 1)", "second");
}

// -----------------------------------------------------------------------------------
// (3) Deterministic descent (D1, ADR-0018 §2, amended). A fact near the b-cluster
// descends root -> B and reports affected_path {B, root}; a broad fact (near the
// root's own embedding, far from both clusters) ALSO descends into B — the cosine
// rule is absolute-space, so B's leaf-centroid {10, 2/3} is simply the best-aligned
// child (s_best ≈ 0.9978 > A's -0.9978). Expectations hand-computed
// from the recurrence.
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

    // B absorbs the {10,0} leaf: the raw consensus mean over {b1,b2,b3,leaf} is
    // still {10,0.5}, but fidelity is the drift from the UNIT consensus: ‖m‖ =
    // √100.25 ≈ 10.0125, m̂(B) = {0.998752, 0.049938}, so fid(B) = m̂(B) − {10,0}.
    CHECK(floats_approx(tree.node(B).fidelity, {-9.0012F, 0.0499F}),
          "B's fidelity must be m̂(B) − {10,0} after absorbing the leaf", "descent-b");
    CHECK(std::fabs(tree.node(B).loss - 9.0014F) <= kTol,
          "B's loss must be ‖fid‖ 9.0014 (dispersion 0, mean child loss 0)", "descent-b");

    // Root sees A (fid {9,0}, loss 9) and B (fid {-9.0012,0.0499}, loss 9.0014):
    // m(root) = mean({-1,0}, {0.998752,0.049938}) = {-0.000624,0.024969} → m̂(root) =
    // {-0.0250, 0.9997}; loss = ‖fid‖ 1.0 + dispersion 0.9750 + mean(9, 9.0014).
    CHECK(floats_approx(tree.node(root).fidelity, {-0.0250F, 0.9997F}),
          "root's fidelity must be m̂(root) after B's update", "descent-b");
    CHECK(std::fabs(tree.node(root).loss - 10.9757F) <= kTol,
          "root's loss must be 10.9757 = ‖fid‖ 1.0 + dispersion 0.9750 + mean child loss",
          "descent-b");
    CHECK(std::fabs(tree.node(leaf_id).loss) <= kTol &&
              floats_approx(tree.node(leaf_id).fidelity, {0.0F, 0.0F}),
          "the new leaf must be 0/0", "descent-b");

    // Siblings untouched: leaves stay 0/0.
    for (const core::NodeId off_path :
         {core::NodeId(2), core::NodeId(3), core::NodeId(5), core::NodeId(6), core::NodeId(7)}) {
        CHECK(tree.node(off_path).loss == 0.0F &&
                  floats_approx(tree.node(off_path).fidelity, {0.0F, 0.0F}),
              "off-path leaves must stay zero-fidelity", "descent-b");
    }
}

// -----------------------------------------------------------------------------------
// (3b) The Descent Rule is absolute-space cosine (ADR-0018 §2, amended): a broad
// fact near the root's own embedding {0,0} but far from both clusters still
// descends into B — s_best ≈ 0.9978 (B's leaf-centroid {10, 2/3}) beats A's
// -0.9978. The old marginal-drift rule stopped such facts at the root (the O(1/n)
// dilution pathology); the cosine rule does not.
// -----------------------------------------------------------------------------------
void run_broad_fact_descends_into_b_subtree() {
    core::Tree tree = make_three_branch_tree();
    core::compute_fidelity_loss(tree, 2);
    FakeEmbedder emb(2);
    // Near the root's own {0,0} embedding and far from the A/B clusters: the old
    // marginal-drift rule accepted at the root, but the cosine rule descends into B
    // (absolute-space alignment beats the root's orthogonal centroid).
    emb.overrides["broad recurring fact"] = {2.0F, 0.0F};
    NoopTreeStore store;

    const maintain::InsertResult res =
        maintain::insert_leaf(tree, emb, store, "broad recurring fact");

    const core::NodeId root = tree.root();
    const core::NodeId B = 4;
    CHECK(res.new_node != root, "new leaf must be distinct from the root", "broad");
    CHECK(contains_id(tree.node(B).child_ids, res.new_node),
          "a broad fact must descend into B and attach under it", "broad");
    CHECK(res.affected_path.size() == 2 && res.affected_path[0] == B &&
              res.affected_path[1] == root,
          "broad-fact affected_path must be {B, root}", "broad");
    CHECK(node_count(tree) == 9, "insert must add exactly one node", "broad");
}

// -----------------------------------------------------------------------------------
// (3c) A genuinely-new fact attaches to the NEAREST leaf-parent without creating a
// new branch (ADR-0018 §2, amended: no γ-fail, no cohesion stop rule). The cohesive
// fixture's children are nearly identical ({1,0} and {1,0.1}); the {-1,0} fact is
// anti-aligned with both (s_best = max(-1, -0.995) ≈ -0.995 → C2's centroid {1,0.1}
// is the least-bad match) — under the old cohesion rule this γ-failed into a new
// internal node; now it simply descends into the best-aligned child C2 (a
// leaf-parent) and attaches directly. Exactly ONE node is added (the leaf), and
// affected_path = {C2, root}.
// -----------------------------------------------------------------------------------
void run_new_fact_attaches_to_nearest_leaf_parent() {
    core::Tree tree = make_cohesive_branch_tree();
    core::compute_fidelity_loss(tree, 2);
    FakeEmbedder emb(2);
    emb.overrides["orthogonal fact"] = {-1.0F, 0.0F};
    NoopTreeStore store;

    const maintain::InsertResult res = maintain::insert_leaf(tree, emb, store, "orthogonal fact");

    const core::NodeId root = tree.root();
    const core::NodeId C2 = 3;
    const core::NodeId leaf = res.new_node;
    CHECK(node_count(tree) == 6, "insert must add exactly one node (no new branch)", "new-fact");
    CHECK(tree.node(leaf).is_leaf, "the new node must be a leaf", "new-fact");
    CHECK(contains_id(tree.node(C2).child_ids, leaf),
          "the new fact must attach directly under the nearest leaf-parent C2", "new-fact");
    CHECK(tree.node(C2).child_ids.size() == 2,
          "C2 must hold its original leaf plus the new leaf (no internal node created)",
          "new-fact");
    CHECK(res.affected_path.size() == 2 && res.affected_path[0] == C2 &&
              res.affected_path[1] == root,
          "affected_path must be {C2, root}", "new-fact");

    // Full DP consistency: rebuild the tree independently and run the whole-tree
    // DP; every stored fidelity/loss must match node-for-node.
    core::Tree recomputed = make_cohesive_branch_tree();
    core::Node extra;
    extra.text = "orthogonal fact";
    extra.is_leaf = true;
    extra.own_embedding = make_emb({-1.0F, 0.0F});
    extra.fidelity = std::vector<float>(2, 0.0F);
    extra.loss = 0.0F;
    recomputed.add_node(std::move(extra));  // id 5
    recomputed.node(0).child_ids = {1, 3};
    recomputed.node(1).child_ids = {2};
    recomputed.node(3).child_ids = {4, 5};
    recomputed.set_root(0);
    core::compute_fidelity_loss(recomputed, 2);

    CHECK(node_count(recomputed) == node_count(tree),
          "independent recompute must match the arena size", "new-fact-dp");
    const std::size_t n = node_count(tree);
    for (std::size_t i = 0; i < n; ++i) {
        const core::Node &a = tree.node(static_cast<core::NodeId>(i));
        const core::Node &b = recomputed.node(static_cast<core::NodeId>(i));
        CHECK(floats_approx(a.fidelity, b.fidelity),
              "insert_leaf's stored fidelity must equal the canonical DP", "new-fact-dp");
        CHECK(std::fabs(a.loss - b.loss) <= kTol,
              "insert_leaf's stored loss must equal the canonical DP", "new-fact-dp");
    }
}

// -----------------------------------------------------------------------------------
// (3d) Leaf-parent attach (ADR-0018 §2, amended): a leaf-parent always accepts the
// new leaf directly — no internal node is created, no descent decision happens. A
// fact near the a-cluster descends root -> A (a leaf-parent) and attaches under A
// with affected_path {A, root}.
// -----------------------------------------------------------------------------------
void run_leaf_parent_attaches_directly() {
    core::Tree tree = make_three_branch_tree();
    core::compute_fidelity_loss(tree, 2);
    FakeEmbedder emb(2);
    emb.overrides["a-cluster fact"] = {-9.0F, 0.0F};
    NoopTreeStore store;

    const maintain::InsertResult res = maintain::insert_leaf(tree, emb, store, "a-cluster fact");

    const core::NodeId root = tree.root();
    const core::NodeId A = 1;
    CHECK(node_count(tree) == 9, "a leaf-parent attach must add exactly one node", "leaf-parent");
    CHECK(contains_id(tree.node(A).child_ids, res.new_node),
          "the fact must attach directly under the leaf-parent A", "leaf-parent");
    CHECK(res.affected_path.size() == 2 && res.affected_path[0] == A &&
              res.affected_path[1] == root,
          "leaf-parent attach affected_path must be {A, root}", "leaf-parent");
    CHECK(tree.node(res.new_node).is_leaf, "the new node must be a leaf", "leaf-parent");
}

// -----------------------------------------------------------------------------------
// (3e) Zero-centroid branch-parent (ADR-0018 §2, amended): a balanced branch-parent
// whose leaf-centroid is exactly zero still descends normally — the C_best argmax
// is over the children's leaf-centroids only, so a zero parent centroid changes
// nothing. The tie case (s_best == 0 for both children) descends into the
// lowest-id child (tie → lowest child_id).
// -----------------------------------------------------------------------------------
void run_zero_centroid_branch_parent() {
    // P(0, emb {0,0}) -> C1(1, {-1,0}) -> leaf(3, {-1,0}); C2(2, {1,0}) -> leaf(4, {1,0}).
    // fid(C1) = fid(C2) = 0, so fid(P) = mean({-1,0},{1,0}) − {0,0} = {0,0} and
    // leaf_centroid(P) = {0,0} + {0,0} = {0,0}.
    core::Tree tree;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    tree.add_node(std::move(p));  // 0
    core::Node c1;
    c1.text = "C1";
    c1.is_leaf = false;
    c1.own_embedding = make_emb({-1.0F, 0.0F});
    tree.add_node(std::move(c1));  // 1
    core::Node c2;
    c2.text = "C2";
    c2.is_leaf = false;
    c2.own_embedding = make_emb({1.0F, 0.0F});
    tree.add_node(std::move(c2));  // 2
    core::Node l1;
    l1.text = "l1";
    l1.is_leaf = true;
    l1.own_embedding = make_emb({-1.0F, 0.0F});
    tree.add_node(std::move(l1));  // 3
    core::Node l2;
    l2.text = "l2";
    l2.is_leaf = true;
    l2.own_embedding = make_emb({1.0F, 0.0F});
    tree.add_node(std::move(l2));  // 4
    tree.node(0).child_ids = {1, 2};
    tree.node(1).child_ids = {3};
    tree.node(2).child_ids = {4};
    tree.set_root(0);
    core::compute_fidelity_loss(tree, 2);

    // (i) A directional fact {1,0} aligned with C2: s_best = 1 > C1's -1 →
    // descend into C2 (a leaf-parent) and attach under it.
    {
        FakeEmbedder emb(2);
        emb.overrides["right fact"] = {1.0F, 0.0F};
        NoopTreeStore store;
        const maintain::InsertResult res = maintain::insert_leaf(tree, emb, store, "right fact");
        CHECK(contains_id(tree.node(2).child_ids, res.new_node),
              "a fact aligned with C2 must descend into C2", "zero-centroid");
        CHECK(res.affected_path.size() == 2 && res.affected_path[0] == 2 &&
                  res.affected_path[1] == 0,
              "affected_path must be {C2, P}", "zero-centroid");
    }

    // (ii) The tie case: a fact {0,1} orthogonal to both children gives s_best == 0
    // for both — the tie descends into the lowest-id child C1.
    {
        FakeEmbedder emb(2);
        emb.overrides["orthogonal fact"] = {0.0F, 1.0F};
        NoopTreeStore store;
        const maintain::InsertResult res =
            maintain::insert_leaf(tree, emb, store, "orthogonal fact");
        CHECK(contains_id(tree.node(1).child_ids, res.new_node),
              "an s_best tie must descend into the lowest-id child C1", "zero-centroid-tie");
        CHECK(res.affected_path.size() == 2 && res.affected_path[0] == 1 &&
                  res.affected_path[1] == 0,
              "tie affected_path must be {C1, P}", "zero-centroid-tie");
        CHECK(node_count(tree) == 7, "both inserts must add exactly one node each",
              "zero-centroid-tie");
    }
}

// -----------------------------------------------------------------------------------
// (3f) Similarity tie (ADR-0018 §2, amended): when two internal children tie on
// s_best, the descent picks the lowest child_id (deterministic, matches ADR-0017
// §10 and ADR-0013). Here P's two children have leaf-centroids {1,1} and {-1,1}
// (P's own {0,1}), and the fact {0,1} aligns with both children at exactly 1/√2 →
// tie → descend into C1 (lowest id), a leaf-parent, and attach directly.
// -----------------------------------------------------------------------------------
void run_similarity_tie_descends_lowest_id() {
    core::Tree tree;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 1.0F});
    tree.add_node(std::move(p));  // 0
    core::Node c1;
    c1.text = "C1";
    c1.is_leaf = false;
    c1.own_embedding = make_emb({1.0F, 1.0F});
    tree.add_node(std::move(c1));  // 1
    core::Node c2;
    c2.text = "C2";
    c2.is_leaf = false;
    c2.own_embedding = make_emb({-1.0F, 1.0F});
    tree.add_node(std::move(c2));  // 2
    core::Node l1;
    l1.text = "l1";
    l1.is_leaf = true;
    l1.own_embedding = make_emb({1.0F, 1.0F});
    tree.add_node(std::move(l1));  // 3
    core::Node l2;
    l2.text = "l2";
    l2.is_leaf = true;
    l2.own_embedding = make_emb({-1.0F, 1.0F});
    tree.add_node(std::move(l2));  // 4
    tree.node(0).child_ids = {1, 2};
    tree.node(1).child_ids = {3};
    tree.node(2).child_ids = {4};
    tree.set_root(0);
    core::compute_fidelity_loss(tree, 2);

    FakeEmbedder emb(2);
    emb.overrides["tie fact"] = {0.0F, 1.0F};
    NoopTreeStore store;

    const maintain::InsertResult res = maintain::insert_leaf(tree, emb, store, "tie fact");

    CHECK(node_count(tree) == 6, "a tie must add exactly one node", "sim-tie");
    CHECK(contains_id(tree.node(1).child_ids, res.new_node),
          "an s_best tie must descend into the lowest-id child C1", "sim-tie");
    CHECK(res.affected_path.size() == 2 && res.affected_path[0] == 1 && res.affected_path[1] == 0,
          "tie affected_path must be {C1, P}", "sim-tie");
    CHECK(tree.node(res.new_node).is_leaf, "the new node must be a leaf", "sim-tie");
}

// -----------------------------------------------------------------------------------
// (3g) Single-child branch-parent (ADR-0018 §2, amended): a branch-parent with ONE
// internal child C₁ is descended through correctly — the new fact follows the only
// child into C₁ (a leaf-parent) and attaches directly. No new internal sibling is
// created (the old cohesion rule γ-failed here for any fact with s_best < 1.0).
// -----------------------------------------------------------------------------------
void run_single_child_branch_parent_descends() {
    core::Tree tree;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    tree.add_node(std::move(p));  // 0
    core::Node c1;
    c1.text = "C1";
    c1.is_leaf = false;
    c1.own_embedding = make_emb({1.0F, 0.0F});
    tree.add_node(std::move(c1));  // 1
    core::Node l1;
    l1.text = "l1";
    l1.is_leaf = true;
    l1.own_embedding = make_emb({1.0F, 0.0F});
    tree.add_node(std::move(l1));  // 2
    tree.node(0).child_ids = {1};
    tree.node(1).child_ids = {2};
    tree.set_root(0);
    core::compute_fidelity_loss(tree, 2);

    FakeEmbedder emb(2);
    emb.overrides["single-child fact"] = {0.0F, 1.0F};
    NoopTreeStore store;

    const maintain::InsertResult res = maintain::insert_leaf(tree, emb, store, "single-child fact");

    const core::NodeId leaf = res.new_node;
    CHECK(node_count(tree) == 4, "insert must add exactly one node (no new branch)",
          "single-child");
    CHECK(tree.node(leaf).is_leaf, "the new node must be a leaf", "single-child");
    CHECK(contains_id(tree.node(1).child_ids, leaf),
          "the fact must descend through the single-child P into C1 and attach there",
          "single-child");
    CHECK(tree.node(1).child_ids.size() == 2,
          "C1 must hold its original leaf plus the new leaf (no internal node created)",
          "single-child");
    CHECK(res.affected_path.size() == 2 && res.affected_path[0] == 1 && res.affected_path[1] == 0,
          "single-child descent affected_path must be {C1, P}", "single-child");
}

// -----------------------------------------------------------------------------------
// (3h) Multi-level descent (ADR-0018 §2, amended): a fact related to an existing
// leaf-parent descends through EVERY branch-parent on the path — root -> X -> Y —
// and attaches under the leaf-parent Y. The descent repeats until the frame is a
// leaf-parent; affected_path = {Y, X, root} (the full ancestor chain).
// -----------------------------------------------------------------------------------
void run_multi_level_descent_to_leaf_parent() {
    // root(0, {0,0}) -> X(1, {10,0}) -> Y(2, {10,0}) -> y1(3, {9,0}), y2(4, {11,0})
    //                   Z(5, {-10,0}) -> z1(6, {-9,0}), z2(7, {-11,0})
    // X is a branch-parent (its only child Y is internal); Y is a leaf-parent.
    core::Tree tree;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.0F, 0.0F});
    tree.add_node(std::move(root));  // 0
    core::Node x;
    x.text = "X";
    x.is_leaf = false;
    x.own_embedding = make_emb({10.0F, 0.0F});
    tree.add_node(std::move(x));  // 1
    core::Node y;
    y.text = "Y";
    y.is_leaf = false;
    y.own_embedding = make_emb({10.0F, 0.0F});
    tree.add_node(std::move(y));  // 2
    core::Node y1;
    y1.text = "y1";
    y1.is_leaf = true;
    y1.own_embedding = make_emb({9.0F, 0.0F});
    tree.add_node(std::move(y1));  // 3
    core::Node y2;
    y2.text = "y2";
    y2.is_leaf = true;
    y2.own_embedding = make_emb({11.0F, 0.0F});
    tree.add_node(std::move(y2));  // 4
    core::Node z;
    z.text = "Z";
    z.is_leaf = false;
    z.own_embedding = make_emb({-10.0F, 0.0F});
    tree.add_node(std::move(z));  // 5
    core::Node z1;
    z1.text = "z1";
    z1.is_leaf = true;
    z1.own_embedding = make_emb({-9.0F, 0.0F});
    tree.add_node(std::move(z1));  // 6
    core::Node z2;
    z2.text = "z2";
    z2.is_leaf = true;
    z2.own_embedding = make_emb({-11.0F, 0.0F});
    tree.add_node(std::move(z2));  // 7
    tree.node(0).child_ids = {1, 5};
    tree.node(1).child_ids = {2};
    tree.node(2).child_ids = {3, 4};
    tree.node(5).child_ids = {6, 7};
    tree.set_root(0);
    core::compute_fidelity_loss(tree, 2);

    FakeEmbedder emb(2);
    emb.overrides["y-cluster fact"] = {10.0F, 0.0F};
    NoopTreeStore store;

    const maintain::InsertResult res = maintain::insert_leaf(tree, emb, store, "y-cluster fact");

    const core::NodeId root_id = tree.root();
    const core::NodeId X = 1;
    const core::NodeId Y = 2;
    const core::NodeId leaf = res.new_node;
    CHECK(node_count(tree) == 9, "insert must add exactly one node", "multi-level");
    CHECK(tree.node(leaf).is_leaf, "the new node must be a leaf", "multi-level");
    CHECK(contains_id(tree.node(Y).child_ids, leaf),
          "the fact must descend root -> X -> Y and attach under the leaf-parent Y", "multi-level");
    CHECK(tree.node(Y).child_ids.size() == 3,
          "Y must hold its two original leaves plus the new leaf", "multi-level");
    CHECK(res.affected_path.size() == 3 && res.affected_path[0] == Y && res.affected_path[1] == X &&
              res.affected_path[2] == root_id,
          "multi-level affected_path must be {Y, X, root}", "multi-level");
    CHECK(tree.node(X).child_ids == std::vector<core::NodeId>({2}),
          "X must keep its single child Y (no new sibling created)", "multi-level");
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
        const core::Node &a = tree.node(static_cast<core::NodeId>(i));
        const core::Node &b = recomputed.node(static_cast<core::NodeId>(i));
        CHECK(floats_approx(a.fidelity, b.fidelity),
              "insert_leaf's stored fidelity must equal the canonical DP", "dp-match");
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
        const maintain::InsertResult res =
            maintain::insert_leaf(tree, emb, store, "cluster-b fact");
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
    CHECK(floats_approx(loaded.node(leaf).fidelity, {0.0F, 0.0F}) && loaded.node(leaf).loss == 0.0F,
          "reloaded leaf must be zero fidelity/loss", "persist");

    CHECK(loaded.node(4).child_ids == std::vector<core::NodeId>({5, 6, 7, 8}),
          "reloaded B's child_ids must include the new leaf last", "persist");
    CHECK(loaded.node(0).child_ids == std::vector<core::NodeId>({1, 4}),
          "reloaded root's child_ids must be unchanged", "persist");

    // Recomputed fidelity/loss survive the round-trip.
    CHECK(floats_approx(loaded.node(4).fidelity, {-9.0012F, 0.0499F}),
          "B's recomputed fidelity must round-trip", "persist");
    CHECK(std::fabs(loaded.node(4).loss - 9.0014F) <= kTol, "B's recomputed loss must round-trip",
          "persist");
    CHECK(floats_approx(loaded.node(0).fidelity, {-0.0250F, 0.9997F}),
          "root's recomputed fidelity must round-trip", "persist");
    CHECK(std::fabs(loaded.node(0).loss - 10.9757F) <= kTol,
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
        } catch (const std::invalid_argument &) {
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
        } catch (const std::invalid_argument &) {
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
        } catch (const std::logic_error &) {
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
        } catch (const std::logic_error &) {
            threw = true;
        }
        CHECK(threw, "embed-dimension mismatch must throw std::logic_error", "fail-fast");
        CHECK(node_count(tree) == 8 && tree.node(4).child_ids.size() == 3,
              "rejected insert must leave the tree untouched", "fail-fast");
    }

    // An internal node on the descent path with an unset own_embedding -> logic_error.
    {
        core::Tree tree = make_three_branch_tree();
        core::compute_fidelity_loss(tree, 2);            // canonical, all embeddings set...
        tree.node(4).own_embedding = core::Embedding{};  // ...then corrupt B's embedding
        FakeEmbedder emb(2);
        emb.overrides["some fact"] = {0.5F, 0.5F};
        NoopTreeStore store;
        bool threw = false;
        try {
            (void)maintain::insert_leaf(tree, emb, store, "some fact");
        } catch (const std::logic_error &) {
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
        } catch (const std::logic_error &) {
            threw = true;
        }
        CHECK(threw, "a leaf root in a non-empty tree must throw std::logic_error", "fail-fast");
        CHECK(node_count(tree) == 1, "rejected insert must not mutate the tree", "fail-fast");
    }
}

// -----------------------------------------------------------------------------------
// (6b) Corrupted leaf-child fail-fast (N1): a leaf child with an unset
// own_embedding is caught BEFORE any mutation. Leaf fidelity is NOT validated
// for placement — global sibling scan uses leaf.own_embedding only (leaf fidelity
// is always zero and DP overwrites it), so a wrong-dim leaf fidelity does not
// block insertion.
// -----------------------------------------------------------------------------------
void run_corrupted_leaf_child_fail_fast() {
    // (i) A leaf child of A with an unset own_embedding — placement needs
    // own_embedding for cosine, so this must fail fast.
    {
        core::Tree tree = make_three_branch_tree();
        core::compute_fidelity_loss(tree, 2);
        tree.node(2).own_embedding = core::Embedding{};  // corrupt leaf a1's embedding
        FakeEmbedder emb(2);
        emb.overrides["a-cluster fact"] = {-9.0F, 0.0F};
        NoopTreeStore store;
        bool threw = false;
        try {
            (void)maintain::insert_leaf(tree, emb, store, "a-cluster fact");
        } catch (const std::logic_error &) {
            threw = true;
        }
        CHECK(threw, "a leaf child with an unset own_embedding must throw std::logic_error",
              "corrupt-leaf");
        CHECK(node_count(tree) == 8, "rejected insert must not add a node", "corrupt-leaf");
    }

    // (ii) A leaf child with a wrong-dim fidelity does NOT block insertion —
    // placement uses own_embedding only and DP overwrites leaf fidelity.
    {
        core::Tree tree = make_three_branch_tree();
        core::compute_fidelity_loss(tree, 2);
        tree.node(2).fidelity = {0.0F, 0.0F, 9.0F};  // size 3 != d_emb 2
        FakeEmbedder emb(2);
        emb.overrides["a-cluster fact"] = {-9.0F, 0.0F};
        NoopTreeStore store;
        bool threw = false;
        maintain::InsertResult res{};
        try {
            res = maintain::insert_leaf(tree, emb, store, "a-cluster fact");
        } catch (const std::logic_error &) {
            threw = true;
        }
        CHECK(!threw,
              "a leaf child with a wrong-dim fidelity must NOT throw — placement uses "
              "own_embedding only",
              "corrupt-leaf-fid");
        CHECK(node_count(tree) == 9, "insert must add exactly one node despite bad leaf fid",
              "corrupt-leaf-fid");
        CHECK(contains_id(tree.node(1).child_ids, res.new_node),
              "the fact must still attach under A", "corrupt-leaf-fid");
        // DP must have repaired the corrupted leaf's fidelity.
        CHECK(floats_approx(tree.node(2).fidelity, {0.0F, 0.0F}),
              "DP must overwrite corrupted leaf fidelity to zero", "corrupt-leaf-fid");
    }
}

// -----------------------------------------------------------------------------------
// (7) no_split: three inserts into a 2-child root — the 3rd leaf attaches DIRECTLY
// to the root (no split, no new internal node). The root is a leaf-parent, so the
// Descent Rule (ADR-0018 §2, amended) always attaches directly — no descent
// decision happens at a leaf-parent.
// -----------------------------------------------------------------------------------
void run_insert_no_split() {
    core::Tree tree;
    FakeEmbedder emb(2);
    emb.overrides["g1"] = {0.0F, 0.0F};
    emb.overrides["g2"] = {1.0F, 0.0F};
    emb.overrides["g3"] = {0.5F, 0.0F};
    NoopTreeStore store;

    (void)maintain::insert_leaf(tree, emb, store, "g1");
    (void)maintain::insert_leaf(tree, emb, store, "g2");
    const maintain::InsertResult res = maintain::insert_leaf(tree, emb, store, "g3");

    const core::NodeId root = tree.root();
    CHECK(res.new_node == 3, "the 3rd leaf must be arena id 3", "no-split");
    CHECK(node_count(tree) == 4, "root + 3 leaves = 4 nodes (no group node)", "no-split");
    CHECK(tree.node(root).child_ids == std::vector<core::NodeId>({1, 2, 3}),
          "the root must hold all three leaves directly (no split)", "no-split");
    CHECK(tree.node(root).child_ids.size() == 3, "the root must hold 3 children (no arity cap)",
          "no-split");
    CHECK(res.affected_path == std::vector<core::NodeId>({root}), "affected_path must be {root}",
          "no-split");
    CHECK(all_leaves_reachable(tree, 3), "all 3 leaves must be reachable from the root",
          "no-split");
    CHECK(tree.node(root).subtree_depth == 1, "root's subtree depth must be 1", "no-split");
}

// -----------------------------------------------------------------------------------
// (8) Descent mode, star equivalence: inserting into a fresh tree always leaves a
// star (root + leaf children — insert never creates internal nodes), so the
// descent rule scans every leaf at the root and must coincide with the global
// rule. 40 inserts across two well-separated clusters under `descent` must
// produce a tree identical to the same inserts under the default global scan
// (every leaf's accepting parent is the root in both).
// -----------------------------------------------------------------------------------
void run_descent_star_equivalence() {
    const int kInsertCount = 40;
    std::vector<std::string> texts;
    std::map<std::string, std::vector<float>> coords;
    for (int i = 0; i < kInsertCount; ++i) {
        const std::string key = (i < 20) ? "A-" + std::to_string(i) : "B-" + std::to_string(i);
        const float x = (i < 20) ? -10.0F - static_cast<float>(i) : 10.0F + static_cast<float>(i);
        texts.push_back(key);
        coords.emplace(key, std::vector<float>{x, 0.0F});
    }

    core::Tree descent_tree;
    FakeEmbedder descent_emb(2);
    descent_emb.overrides = coords;
    NoopTreeStore descent_store;
    maintain::InsertOptions descent_opts;
    descent_opts.descent = true;
    for (const std::string &text : texts) {
        (void)maintain::insert_leaf(descent_tree, descent_emb, descent_store, text, descent_opts);
    }

    core::Tree global_tree;
    FakeEmbedder global_emb(2);
    global_emb.overrides = coords;
    NoopTreeStore global_store;
    for (const std::string &text : texts) {
        (void)maintain::insert_leaf(global_tree, global_emb, global_store, text);
    }

    CHECK(node_count(descent_tree) == 41 && node_count(global_tree) == 41,
          "star equivalence must hold 40 leaves + root in both trees", "descent-star");
    CHECK(trees_identical(descent_tree, global_tree),
          "descent on a star tree must produce the same tree as the global scan", "descent-star");
    const std::map<core::NodeId, core::NodeId> descent_parents = build_parent_map(descent_tree);
    const std::map<core::NodeId, core::NodeId> global_parents = build_parent_map(global_tree);
    CHECK(descent_parents == global_parents,
          "descent and global parent maps must coincide on a star tree", "descent-star");
    const core::NodeId root = descent_tree.root();
    for (const auto &entry : descent_parents) {
        CHECK(entry.second == root, "every leaf's parent must be the root on a star tree",
              "descent-star");
    }
}

// -----------------------------------------------------------------------------------
// (8b) Descent mode, bushy branch: a fact near the A-cluster ({-9.5, 0}) descends
// root -> PA (the leaf-parent whose centroid {-10, 0} is the best-aligned child
// centroid; PB's {9, 0} is anti-aligned) and attaches under PA. PA's children stay
// all leaves (Layer Invariant). A B-side insert must land under PB, proving the
// two semantic groups are routed separately.
// -----------------------------------------------------------------------------------
void run_descent_bushy_branch() {
    core::Tree tree = make_two_group_tree();
    core::compute_fidelity_loss(tree, 2);
    FakeEmbedder emb(2);
    emb.overrides["A3"] = {-9.5F, 0.0F};
    NoopTreeStore store;
    maintain::InsertOptions opts;
    opts.descent = true;

    const maintain::InsertResult res = maintain::insert_leaf(tree, emb, store, "A3", opts);

    const core::NodeId root = tree.root();
    const core::NodeId PA = 1;
    const core::NodeId PB = 4;
    const core::NodeId leaf = res.new_node;
    CHECK(node_count(tree) == 7, "a descent insert must add exactly one node", "descent-bushy");
    CHECK(tree.node(leaf).is_leaf, "the descent insert must create a leaf", "descent-bushy");
    CHECK(contains_id(tree.node(PA).child_ids, leaf),
          "a fact near the A-cluster must descend into the leaf-parent PA", "descent-bushy");
    CHECK(!contains_id(tree.node(PB).child_ids, leaf),
          "the A-cluster fact must not attach under the B-cluster parent", "descent-bushy");
    CHECK(tree.node(PA).child_ids.size() == 3, "PA must hold A1, A2 and the new A3 leaf",
          "descent-bushy");
    CHECK(res.affected_path.size() == 2 && res.affected_path[0] == PA &&
              res.affected_path[1] == root,
          "descent affected_path must be {PA, root}", "descent-bushy");
    // Layer Invariant: the accepting parent's children are all leaves.
    bool all_leaves = true;
    for (const core::NodeId cid : tree.node(PA).child_ids) {
        if (!tree.node(cid).is_leaf) {
            all_leaves = false;
        }
    }
    CHECK(all_leaves, "PA must remain a leaf-parent (all children leaves)", "descent-bushy");

    // A B-side fact must be routed into PB, not PA.
    emb.overrides["B2"] = {9.5F, 0.0F};
    const maintain::InsertResult res_b = maintain::insert_leaf(tree, emb, store, "B2", opts);
    CHECK(node_count(tree) == 8, "the second descent insert must add exactly one node",
          "descent-bushy");
    CHECK(contains_id(tree.node(PB).child_ids, res_b.new_node),
          "a fact near the B-cluster must descend into the leaf-parent PB", "descent-bushy");
    CHECK(!contains_id(tree.node(PA).child_ids, res_b.new_node),
          "the B-cluster fact must not attach under PA", "descent-bushy");
    CHECK(res_b.affected_path.size() == 2 && res_b.affected_path[0] == PB &&
              res_b.affected_path[1] == root,
          "B-side descent affected_path must be {PB, root}", "descent-bushy");
}

// -----------------------------------------------------------------------------------
// (8c) Descent mode, determinism: the same descent insert sequence run twice on
// fresh copies of the same tree must produce identical trees and identical
// affected_paths. The sequence includes an exact cosine tie ({0, 1} against the
// two child centroids), pinning the hard determinism contract (tie → lowest
// child id) for the descent rule.
// -----------------------------------------------------------------------------------
void run_descent_determinism() {
    core::Tree first = make_two_group_tree();
    core::compute_fidelity_loss(first, 2);
    FakeEmbedder first_emb(2);
    first_emb.overrides["A3"] = {-9.5F, 0.0F};
    first_emb.overrides["B2"] = {9.5F, 0.0F};
    first_emb.overrides["mid"] = {0.0F, 1.0F};
    NoopTreeStore first_store;
    maintain::InsertOptions opts;
    opts.descent = true;
    const maintain::InsertResult first_a =
        maintain::insert_leaf(first, first_emb, first_store, "A3", opts);
    const maintain::InsertResult first_b =
        maintain::insert_leaf(first, first_emb, first_store, "B2", opts);
    const maintain::InsertResult first_c =
        maintain::insert_leaf(first, first_emb, first_store, "mid", opts);

    core::Tree second = make_two_group_tree();
    core::compute_fidelity_loss(second, 2);
    FakeEmbedder second_emb(2);
    second_emb.overrides["A3"] = {-9.5F, 0.0F};
    second_emb.overrides["B2"] = {9.5F, 0.0F};
    second_emb.overrides["mid"] = {0.0F, 1.0F};
    NoopTreeStore second_store;
    const maintain::InsertResult second_a =
        maintain::insert_leaf(second, second_emb, second_store, "A3", opts);
    const maintain::InsertResult second_b =
        maintain::insert_leaf(second, second_emb, second_store, "B2", opts);
    const maintain::InsertResult second_c =
        maintain::insert_leaf(second, second_emb, second_store, "mid", opts);

    CHECK(trees_identical(first, second), "the same descent sequence must produce identical trees",
          "descent-det");
    CHECK(first_a.affected_path == second_a.affected_path &&
              first_b.affected_path == second_b.affected_path &&
              first_c.affected_path == second_c.affected_path,
          "descent affected_paths must be identical across runs", "descent-det");
    CHECK(first_a.affected_path == std::vector<core::NodeId>({1, 0}) &&
              first_b.affected_path == std::vector<core::NodeId>({4, 0}),
          "A3 must descend to PA and B2 to PB", "descent-det");
    // The {0, 1} fact ties both child centroids at the root (cos 0.0 exactly):
    // the tie must descend into the lowest-id child PA, whose lowest-id leaf A1
    // then accepts.
    CHECK(first_c.affected_path == std::vector<core::NodeId>({1, 0}),
          "an exact cosine tie must descend into the lowest-id child (PA)", "descent-det");
    CHECK(contains_id(first.node(1).child_ids, first_c.new_node),
          "the tied fact must attach under PA", "descent-det");
}

// -----------------------------------------------------------------------------------
// (8d) Descent mode, empty-tree first insert: identical to the global rule — the
// first insert creates the internal root (birth embedding = the leaf's) and
// attaches the leaf below it; affected_path {root}.
// -----------------------------------------------------------------------------------
void run_descent_empty_tree_first_insert() {
    core::Tree tree;
    FakeEmbedder emb(3);
    emb.overrides["alice fact"] = {1.0F, 2.0F, 3.0F};
    NoopTreeStore store;
    maintain::InsertOptions opts;
    opts.descent = true;

    const maintain::InsertResult res = maintain::insert_leaf(tree, emb, store, "alice fact", opts);

    CHECK(!tree.empty(), "descent first insert must leave a non-empty tree", "descent-empty");
    CHECK(node_count(tree) == 2, "descent first insert must produce root + one leaf",
          "descent-empty");
    const core::NodeId root = tree.root();
    CHECK(!tree.node(root).is_leaf, "descent first insert must create an internal root",
          "descent-empty");
    CHECK(tree.node(root).child_ids.size() == 1 && tree.node(root).child_ids[0] == res.new_node,
          "the root must have exactly one leaf child", "descent-empty");
    CHECK(res.affected_path.size() == 1 && res.affected_path[0] == root,
          "descent first-insert affected_path must be {root}", "descent-empty");

    // Identical to the global rule: rebuild with the default options and compare.
    core::Tree global_tree;
    FakeEmbedder global_emb(3);
    global_emb.overrides["alice fact"] = {1.0F, 2.0F, 3.0F};
    NoopTreeStore global_store;
    (void)maintain::insert_leaf(global_tree, global_emb, global_store, "alice fact");
    CHECK(trees_identical(tree, global_tree),
          "descent first insert must be identical to the global first insert", "descent-empty");
}

}  // namespace

int main() {
    run_empty_tree_first_insert();
    run_second_insert_under_root();
    run_descent_into_b_subtree();
    run_broad_fact_descends_into_b_subtree();
    run_new_fact_attaches_to_nearest_leaf_parent();
    run_leaf_parent_attaches_directly();
    run_zero_centroid_branch_parent();
    run_similarity_tie_descends_lowest_id();
    run_single_child_branch_parent_descends();
    run_multi_level_descent_to_leaf_parent();
    run_dp_propagation_matches_canonical();
    run_persistence_round_trip();
    run_fail_fast();
    run_corrupted_leaf_child_fail_fast();
    run_insert_no_split();
    run_descent_star_equivalence();
    run_descent_bushy_branch();
    run_descent_determinism();
    run_descent_empty_tree_first_insert();

    if (g_failures == 0) {
        std::printf("setr-maintain-insert-leaf-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-maintain-insert-leaf-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
