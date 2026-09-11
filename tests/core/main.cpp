// Regression + structural tests for the tree-cover algorithm (ADR-0017).
//
// Zero-dependency assert-based harness: no third-party framework. Each `run_*`
// function builds a tree in code (explicit fidelity/loss + a minimal fixed-dim
// embedder) and asserts real programmatic properties — valid cover (every leaf
// covered at least once), budget bound, exact-fit semantics, NaN/inf-freedom,
// dimension-mismatch fail-fast, the carry model, tie-break order, overlap, and the
// optional quality floor.
//
// Capability is driven through `Node.loss` and `subtree_depth` (fidelity = zeros(kDim), own
// embeddings empty for every node): with beta=1 the per-child score equals the depth-normalized
// loss term, so all children of the same parent have EQUAL scores and the heap tie-breaks by
// child_id ASCENDING (ADR-0017 §10). loss_baseline retired (ADR-0023).
//
// Token cost = max(1, text.size()/4); use exactly 4*N 'x' chars for N tokens.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "setr/core/capability.hpp"
#include "setr/core/context.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/embedding.hpp"
#include "setr/core/faithfulness.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/query.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_cover.hpp"
#include "setr/core/tree_node.hpp"

namespace core = setr::core;

namespace {

// Failure counter + CHECK macro (assert-like, non-aborting, prints + counts).
int g_failures = 0;
#define CHECK(cond, msg, tag)                                                                      \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            ++g_failures;                                                                          \
            std::fprintf(stderr, "  FAIL: %s | %s\n", (msg), (tag));                               \
        }                                                                                          \
    } while (0)

// Approximate float comparison helpers (same tolerance and shape as the maintain
// fixtures): componentwise |a-b| <= kTol, with empty vs all-zero treated equal
// for PERF 5 leaves (which store no fidelity vector at all).
constexpr double kTol = 1e-4;

bool floats_approx(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) {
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

constexpr std::size_t kDim = 4;  // ambient embedder dim (matches layout)
constexpr std::array<std::size_t, 10> kBudgets{1, 2, 3, 5, 10, 20, 50, 100, 200, 1000};

// A minimal fixed-dim embedder. On the query path `select_tree_cover` only queries
// `dim()` (the per-node embed was removed — Major #3); `embed` is provided for
// interface completeness and returns a zero vector of the ambient dimension.
struct TestEmbedder : core::Embedder {
    std::size_t dim() const override { return kDim; }
    std::vector<float> embed(std::string_view) const override {
        return std::vector<float>(kDim, 0.0F);
    }
};

// Query-surface embedder for the public `retrieve` seam. Returns a fixed NON-zero vector
// (so L2-normalization stays finite) and counts how many times `embed` is invoked — the
// prompt must be embedded exactly ONCE per `retrieve` call (normalize-once, ADR-0005 §5),
// since select_tree_cover only reads `dim()` and the stored fidelity/loss.
struct CountingEmbedder : core::Embedder {
    mutable std::size_t embed_calls{0};
    std::size_t dim() const override { return kDim; }
    std::vector<float> embed(std::string_view) const override {
        ++embed_calls;
        return std::vector<float>{1.0F, 0.0F, 0.0F, 0.0F};
    }
};

// Corrupted-contract embedders for the retrieve() fail-fast paths: `embed` returns a
// vector whose dimension disagrees with `dim()`, or an empty vector.
struct WrongDimEmbedder : core::Embedder {
    std::size_t dim() const override { return kDim + 1; }
    std::vector<float> embed(std::string_view) const override {
        return std::vector<float>(kDim, 1.0F);  // non-zero, but kDim != dim() == kDim+1
    }
};

struct EmptyEmbedder : core::Embedder {
    std::size_t dim() const override { return kDim; }
    std::vector<float> embed(std::string_view) const override { return {}; }
};

// Convenience token estimator mirroring the implementation (used to double-check
// `cover.token_count`, so it is deliberately re-derived here, not shared).
std::size_t estimate_tokens(const std::string &text) {
    return std::max<std::size_t>(1, text.size() / 4);
}

// Builds a flat index-addressed arena, assigning ids in insertion order (0,1,2,...).
struct Builder {
    core::Tree tree;
    core::NodeId next{0};

    // text: characters (controls token cost); leaf: leaf flag; loss: capability signal.
    core::NodeId add(std::string text, bool leaf, float loss) {
        core::Node n;
        n.text = std::move(text);
        n.is_leaf = leaf;
        n.fidelity = std::vector<float>(kDim, 0.0F);  // ambient-dim fidelity for every node
        n.loss = loss;
        tree.add_node(std::move(n));
        return next++;
    }

    void link(core::NodeId parent, std::vector<core::NodeId> kids) {
        tree.node(parent).child_ids = std::move(kids);
    }

    // An internal node costing `tokens` tokens.
    core::NodeId internal(std::size_t tokens, float loss) {
        return add(std::string(4 * tokens, 'i'), /*leaf=*/false, loss);
    }
    // A leaf costing `tokens` tokens (never carried by definition).
    core::NodeId leaf(std::size_t tokens) {
        return add(std::string(4 * tokens, 'l'), /*leaf=*/true, 0.0F);
    }
};

// A valid tree cover (ADR-0017 §1): every leaf is covered AT LEAST ONCE by a selected
// ancestor/self, and `token_count` equals the sum of the selected nodes' token costs.
// NOT an antichain — an ancestor and its descendant may coexist (layered detail).
bool is_valid_cover(const core::Tree &tree, const core::TreeCover &cover) {
    if (cover.nodes.empty()) {
        return false;
    }
    std::unordered_set<core::NodeId> selected;
    std::size_t sum = 0;
    for (const core::SelectedNode &s : cover.nodes) {
        selected.insert(s.id);
        sum += estimate_tokens(s.node->text);
    }
    if (sum != cover.token_count) {
        return false;
    }
    std::function<bool(core::NodeId, std::size_t)> check = [&](core::NodeId id,
                                                               std::size_t count) -> bool {
        count += (selected.count(id) ? 1u : 0u);
        const std::vector<core::NodeId> kids = tree.children(id);
        if (kids.empty()) {
            return count >= 1;  // leaf must be covered by at least one selected ancestor/self
        }
        for (core::NodeId child : kids) {
            if (!check(child, count)) {
                return false;
            }
        }
        return true;
    };
    return check(tree.root(), 0);
}

std::vector<core::NodeId> selected_ids(const core::TreeCover &cover) {
    std::vector<core::NodeId> ids;
    ids.reserve(cover.nodes.size());
    for (const core::SelectedNode &s : cover.nodes) {
        ids.push_back(s.id);
    }
    return ids;
}

bool contains(const std::vector<core::NodeId> &ids, core::NodeId id) {
    for (core::NodeId i : ids) {
        if (i == id) {
            return true;
        }
    }
    return false;
}

void assert_valid_within_budget(const core::Tree &tree, const core::TreeCover &cover,
                                std::size_t max_tokens, const char *tag) {
    CHECK(cover.token_count <= max_tokens, "token_count must not exceed budget",
          ("[" + std::string(tag) + " max=" + std::to_string(max_tokens)).c_str());
    CHECK(is_valid_cover(tree, cover), "cover must be a valid every-leaf-covered cover",
          ("[" + std::string(tag) + " max=" + std::to_string(max_tokens)).c_str());
}

// -----------------------------------------------------------------------------------
// (a) Aggregate-overflow repro: Root->X,Y; X->R,S; R->r1,r2; S->s1,s2; Y->y1,y2;
//     leaves 10, internals 5, max=12. The heap selects X and Y (each 5 tokens) but
//     discards every 10-token leaf (5+10>12), so the cover is {X, Y} at 10 tokens.
// -----------------------------------------------------------------------------------
void run_aggregate_overflow_repro() {
    Builder b;
    const core::NodeId root = b.internal(5, 1.0F);  // id 0
    const core::NodeId X = b.internal(5, 1.0F);
    const core::NodeId Y = b.internal(5, 1.0F);
    const core::NodeId R = b.internal(5, 1.0F);
    const core::NodeId S = b.internal(5, 1.0F);
    const core::NodeId r1 = b.leaf(10);
    const core::NodeId r2 = b.leaf(10);
    const core::NodeId s1 = b.leaf(10);
    const core::NodeId s2 = b.leaf(10);
    const core::NodeId y1 = b.leaf(10);
    const core::NodeId y2 = b.leaf(10);
    b.link(R, {r1, r2});
    b.link(S, {s1, s2});
    b.link(X, {R, S});
    b.link(Y, {y1, y2});
    b.link(root, {X, Y});
    b.tree.set_root(root);

    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{/*beta=*/1.0F, /*tau=*/0.5F};

    const core::TreeCover cover = core::select_tree_cover(b.tree, emb, q_unit, cal, 12);
    assert_valid_within_budget(b.tree, cover, 12, "aggregate-overflow repro");
    const std::vector<core::NodeId> ids = selected_ids(cover);
    CHECK(ids.size() == 2 && contains(ids, X) && contains(ids, Y),
          "expected {X, Y} as the selected representatives", "aggregate-overflow repro");
    CHECK(cover.token_count == 10, "token_count = X+Y = 10", "aggregate-overflow repro");
}

// -----------------------------------------------------------------------------------
// (b) Frame collapse to {X} + continue to later sibling. X's two 7-token children
//     (7+7>12) are discarded, so X stays selected; Y likewise. Result {X,Y} at 10.
// -----------------------------------------------------------------------------------
void run_frame_collapse_to_x_continues_sibling() {
    Builder b;
    const core::NodeId root = b.internal(5, 1.0F);  // id 0
    const core::NodeId X = b.internal(5, 1.0F);
    const core::NodeId Y = b.internal(5, 1.0F);
    const core::NodeId A = b.internal(7, 1.0F);  // 7-token children make X's frame overflow
    const core::NodeId B = b.internal(7, 1.0F);
    const core::NodeId a1 = b.leaf(10);
    const core::NodeId a2 = b.leaf(10);
    const core::NodeId b1 = b.leaf(10);
    const core::NodeId b2 = b.leaf(10);
    const core::NodeId y1 = b.leaf(10);
    const core::NodeId y2 = b.leaf(10);
    b.link(A, {a1, a2});
    b.link(B, {b1, b2});
    b.link(X, {A, B});
    b.link(Y, {y1, y2});
    b.link(root, {X, Y});
    b.tree.set_root(root);

    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{1.0F, 0.5F};

    const core::TreeCover cover = core::select_tree_cover(b.tree, emb, q_unit, cal, 12);
    assert_valid_within_budget(b.tree, cover, 12, "frame collapse to X");
    CHECK(cover.token_count == 10, "X-frame collapse must produce {X,Y} at 10 tokens",
          "frame collapse to X");
    const std::vector<core::NodeId> ids = selected_ids(cover);
    CHECK(ids.size() == 2 && contains(ids, X) && contains(ids, Y),
          "expected {X, Y} as the selected representatives", "frame collapse to X");
}

// -----------------------------------------------------------------------------------
// (c) Original reviewer counterexample: Root->A,B; A->a1(10),a2(10); B->b1(40),b2(10);
//     max=50. Heap trace (all scores = loss(parent) = 1.0, tie-break child_id asc):
//       select root (5). Push A(1),B(2).
//       Pop A: delta=5, 5+5=10<=50 -> commit A (10). Push a1(3),a2(4).
//       Pop B: root's children {A,B} now all selected -> root carried, delta=5-5=0,
//             10+0=10<=50 -> commit B (10). Push b1(5),b2(6).
//       Pop a1: delta=10, 10+10=20<=50 -> commit a1 (20).
//       Pop a2: A's children {a1,a2} all selected -> A carried, delta=10-5=5,
//             20+5=25<=50 -> commit a2 (25).
//       Pop b1: delta=40, 25+40=65>50 -> discard b1.
//       Pop b2: delta=10, 25+10=35<=50 -> commit b2 (35).
//     Result (non-carried, tree order): {a1, a2, B, b2} at 35 tokens.
// -----------------------------------------------------------------------------------
void run_original_counterexample() {
    Builder b;
    const core::NodeId root = b.internal(5, 1.0F);  // id 0
    const core::NodeId A = b.internal(5, 1.0F);     // id 1
    const core::NodeId B = b.internal(5, 1.0F);     // id 2
    const core::NodeId a1 = b.leaf(10);             // id 3
    const core::NodeId a2 = b.leaf(10);             // id 4
    const core::NodeId b1 = b.leaf(40);             // id 5
    const core::NodeId b2 = b.leaf(10);             // id 6
    b.link(A, {a1, a2});
    b.link(B, {b1, b2});
    b.link(root, {A, B});
    b.tree.set_root(root);

    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{1.0F, 0.5F};

    const core::TreeCover cover = core::select_tree_cover(b.tree, emb, q_unit, cal, 50);
    assert_valid_within_budget(b.tree, cover, 50, "original counterexample");
    const std::vector<core::NodeId> ids = selected_ids(cover);
    CHECK(ids.size() == 4 && contains(ids, a1) && contains(ids, a2) && contains(ids, B) &&
              contains(ids, b2),
          "expected {a1, a2, B, b2}", "original counterexample");
    CHECK(cover.token_count == 10 + 10 + 5 + 10, "token_count = a1+a2+B+b2 = 35",
          "original counterexample");
}

// -----------------------------------------------------------------------------------
// (d) Budget spread {1,2,3,5,10,20,50,100,200,1000}: valid cover + token_count<=max
//     for wide / deep / single-node / overflow-with-prior-siblings trees. All nodes are
//     1 token so the root always fits and `<=max` is asserted at every budget (>=1).
// -----------------------------------------------------------------------------------
void run_budget_spread() {
    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{1.0F, 0.5F};

    // --- wide: root -> 10 internal children, each -> 5 leaves. ---
    for (std::size_t budget : kBudgets) {
        Builder b;
        const core::NodeId root = b.internal(1, 1.0F);
        std::vector<core::NodeId> kids;
        for (std::size_t c = 0; c < 10; ++c) {
            const core::NodeId child = b.internal(1, 1.0F);
            kids.push_back(child);
            std::vector<core::NodeId> leaves;
            leaves.reserve(5);
            for (std::size_t l = 0; l < 5; ++l) {
                leaves.push_back(b.leaf(1));
            }
            b.link(child, leaves);
        }
        b.link(root, kids);
        b.tree.set_root(root);
        const core::TreeCover cover = core::select_tree_cover(b.tree, emb, q_unit, cal, budget);
        assert_valid_within_budget(b.tree, cover, budget, "wide");
    }

    // --- deep: root -> A1 -> A2 -> ... -> A6 -> leaf (all internal). ---
    for (std::size_t budget : kBudgets) {
        Builder b;
        core::NodeId parent = b.internal(1, 1.0F);
        const core::NodeId root = parent;
        for (int d = 0; d < 6; ++d) {
            core::NodeId child = b.internal(1, 1.0F);
            b.link(parent, {child});
            parent = child;
        }
        b.link(parent, {b.leaf(1)});
        b.tree.set_root(root);
        const core::TreeCover cover = core::select_tree_cover(b.tree, emb, q_unit, cal, budget);
        assert_valid_within_budget(b.tree, cover, budget, "deep");
    }

    // --- single node (root is a leaf). ---
    for (std::size_t budget : kBudgets) {
        Builder b;
        const core::NodeId root = b.leaf(1);
        b.tree.set_root(root);
        const core::TreeCover cover = core::select_tree_cover(b.tree, emb, q_unit, cal, budget);
        assert_valid_within_budget(b.tree, cover, budget, "single-node");
        const std::vector<core::NodeId> ids = selected_ids(cover);
        CHECK(ids.size() == 1 && ids[0] == root, "single-node cover must be the root",
              "single-node");
    }

    // --- overflow with prior siblings: root -> A,B,C, each -> 2 leaves (1 token). ---
    for (std::size_t budget : kBudgets) {
        Builder b;
        const core::NodeId root = b.internal(1, 1.0F);
        std::vector<core::NodeId> kids;
        for (std::size_t c = 0; c < 3; ++c) {
            const core::NodeId child = b.internal(1, 1.0F);
            kids.push_back(child);
            b.link(child, {b.leaf(1), b.leaf(1)});
        }
        b.link(root, kids);
        b.tree.set_root(root);
        const core::TreeCover cover = core::select_tree_cover(b.tree, emb, q_unit, cal, budget);
        assert_valid_within_budget(b.tree, cover, budget, "overflow-with-prior-siblings");
    }
}

// -----------------------------------------------------------------------------------
// (e) max_tokens == 0 -> empty (degenerate) cover.
// -----------------------------------------------------------------------------------
void run_zero_budget() {
    Builder b;
    const core::NodeId root = b.internal(1, 1.0F);
    b.link(root, {b.leaf(1), b.leaf(1)});
    b.tree.set_root(root);

    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{1.0F, 0.5F};
    const core::TreeCover cover = core::select_tree_cover(b.tree, emb, q_unit, cal, 0);
    CHECK(cover.nodes.empty(), "max_tokens==0 must yield an empty cover", "zero budget");
    CHECK(cover.token_count == 0, "empty cover token_count must be 0", "zero budget");
}

// -----------------------------------------------------------------------------------
// (f) Exact-fit is allowed (strict `>`): a leaf of exactly max tokens selects; an
//     exact-fit internal selection is not treated as an overflow.
// -----------------------------------------------------------------------------------
void run_exact_fit_allowed() {
    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{1.0F, 0.5F};

    // root is internal; a single 10-token leaf with max=10 must be selected (10==10).
    // Selecting the leaf carries the root (its only child), so the cover is {leaf10}.
    {
        Builder b;
        const core::NodeId root = b.internal(5, 1.0F);
        const core::NodeId leaf10 = b.leaf(10);
        b.link(root, {leaf10});
        b.tree.set_root(root);
        const core::TreeCover cover = core::select_tree_cover(b.tree, emb, q_unit, cal, 10);
        assert_valid_within_budget(b.tree, cover, 10, "exact fit leaf");
        CHECK(cover.token_count == 10, "exact fit (10==10) must select the leaf, not overflow",
              "exact fit leaf");
        CHECK(contains(selected_ids(cover), leaf10), "exact-fit leaf must be selected",
              "exact fit leaf");
    }

    // Strict `>`: two 10-token leaves with max=10. Neither fits alongside the root
    // (5+10>10), so the cover degrades to {root} at 5 tokens (not both leaves).
    {
        Builder b;
        const core::NodeId root = b.internal(5, 1.0F);
        const core::NodeId l1 = b.leaf(10);
        const core::NodeId l2 = b.leaf(10);
        b.link(root, {l1, l2});
        b.tree.set_root(root);
        const core::TreeCover cover = core::select_tree_cover(b.tree, emb, q_unit, cal, 10);
        assert_valid_within_budget(b.tree, cover, 10, "strict overflow");
        const std::vector<core::NodeId> ids = selected_ids(cover);
        CHECK(ids.size() == 1 && ids[0] == root,
              "strict `>` overflow must degrade to {root}, not select both leaves",
              "strict overflow");
    }
}

// -----------------------------------------------------------------------------------
// (g) loss_baseline retired (ADR-0023): capability must not produce NaN/inf — the
//     loss term stays finite and every per-child score stays finite (no guard exists).
// -----------------------------------------------------------------------------------
void run_zero_loss_baseline() {
    Builder b;
    const core::NodeId root = b.internal(5, 1.0F);
    const core::NodeId l1 = b.leaf(5);
    const core::NodeId l2 = b.leaf(5);
    b.link(root, {l1, l2});
    b.tree.set_root(root);

    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{/*beta=*/1.0F, /*tau=*/std::nullopt};

    const core::TreeCover cover = core::select_tree_cover(b.tree, emb, q_unit, cal, 50);
    CHECK(is_valid_cover(b.tree, cover), "cover must remain valid (loss_baseline retired)",
          "zero loss baseline");
    // Every per-child capability score must stay finite (no baseline division).
    std::function<void(core::NodeId)> check_edges = [&](core::NodeId id) {
        const core::Node &parent = b.tree.node(id);
        for (core::NodeId child : b.tree.children(id)) {
            const float score = core::capability_score(parent, b.tree.node(child), q_unit, cal);
            CHECK(std::isfinite(score), "capability_score must be finite (no inf/NaN)",
                  "zero loss baseline");
            check_edges(child);
        }
    };
    check_edges(root);
}

// -----------------------------------------------------------------------------------
// (g2) Depth-normalized loss term (Option B): capability_score divides the
//     parent's raw loss by (subtree_depth + 1) before comparing against the
//     per-level loss_baseline, so two parents with the SAME raw loss but
//     different subtree depths produce DIFFERENT loss terms — the deeper parent
//     contributes less (its loss is spread over more levels). The directional
//     term is 0 here (empty embeddings, zero fidelity), so the score equals the
//     loss term exactly; all values are binary-exact.
// -----------------------------------------------------------------------------------
void run_per_level_loss_term() {
    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{/*beta=*/1.0F, /*tau=*/std::nullopt};

    core::Node shallow;  // raw loss 4.0 at subtree_depth 1 -> per-level 2.0
    shallow.loss = 4.0F;
    shallow.subtree_depth = 1;
    core::Node deep;  // raw loss 4.0 at subtree_depth 3 -> per-level 1.0
    deep.loss = 4.0F;
    deep.subtree_depth = 3;
    core::Node child;  // empty embedding/fidelity: no directional contribution

    const float shallow_term = core::capability_score(
        shallow, child, q_unit, cal);  // beta=1 * per_level_loss 2.0 (=4/(1+1)) => 2.0
    const float deep_term = core::capability_score(
        deep, child, q_unit, cal);  // beta=1 * per_level_loss 1.0 (=4/(3+1)) => 1.0
    CHECK(shallow_term == 2.0F, "loss 4 at depth 1: per-level 2.0 must be term 2.0",
          "per-level loss");
    CHECK(deep_term == 1.0F, "loss 4 at depth 3: per-level 1.0 must be term 1.0", "per-level loss");
    CHECK(shallow_term != deep_term,
          "the same raw loss at different depths must produce different loss terms",
          "per-level loss");

    // Zero-baseline guard with normalization in place: no baseline division, so
    // per_level_loss 1.0 (=4/(3+1)) must remain finite even for a deep parent.
    const core::Calibration zero{/*beta=*/1.0F, /*tau=*/std::nullopt};
    const float zero_score = core::capability_score(deep, child, q_unit, zero);
    CHECK(std::isfinite(zero_score) && zero_score == 1.0F,
          "must yield per_level_loss 1.0 (no baseline division) with normalization (no inf/NaN)",
          "per-level loss zero");
}

// -----------------------------------------------------------------------------------
// (h) Fidelity/embedding dimension mismatch must fail fast (logic_error) — the single
//     boundary check performs it once (no per-node embedding, Major #3).
// -----------------------------------------------------------------------------------
void run_dimension_mismatch_throws() {
    Builder b;
    const core::NodeId root = b.internal(5, 1.0F);
    b.link(root, {b.leaf(5), b.leaf(5)});
    b.tree.set_root(root);
    // Corrupt the root's fidelity dimension so it no longer matches the ambient dim.
    b.tree.node(root).fidelity = std::vector<float>(kDim + 1, 0.0F);

    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{1.0F, 0.5F};

    bool threw = false;
    try {
        (void)core::select_tree_cover(b.tree, emb, q_unit, cal, 50);
    } catch (const std::logic_error &) {
        threw = true;
    }
    CHECK(threw, "fidelity dimension mismatch must throw std::logic_error", "dim mismatch");
}

// -----------------------------------------------------------------------------------
// (i) Empty tree: `select_tree_cover` must return an empty cover (no throw) rather than
//     dereferencing a nonexistent root (which would throw std::out_of_range).
// -----------------------------------------------------------------------------------
void run_empty_tree() {
    const core::Tree tree;  // default-constructed: no nodes at all

    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{1.0F, 0.5F};

    bool threw = false;
    core::TreeCover cover;
    try {
        cover = core::select_tree_cover(tree, emb, q_unit, cal, 100);
    } catch (const std::out_of_range &) {
        threw = true;
    }
    CHECK(!threw, "empty tree must not throw std::out_of_range", "empty tree");
    CHECK(cover.nodes.empty(), "empty tree must yield an empty cover", "empty tree");
    CHECK(cover.token_count == 0, "empty-tree cover token_count must be 0", "empty tree");
}

// -----------------------------------------------------------------------------------
// (j) Degenerate last resort: even the root's own text exceeds `max_tokens`. The root
//     (100 tokens) alone exceeds the 50-token budget, so the cover MUST degenerate to
//     the root as the sole representative. That single forced node may legally push
//     `token_count > max_tokens`, but it must still form a valid cover.
// -----------------------------------------------------------------------------------
void run_root_over_budget() {
    Builder b;
    const core::NodeId root = b.internal(100, 1.0F);  // root text alone = 100 tokens > 50
    b.link(root, {b.leaf(100), b.leaf(100)});         // huge leaves force escalation to root
    b.tree.set_root(root);

    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{1.0F, 0.5F};
    const std::size_t max_tokens = 50;

    const core::TreeCover cover = core::select_tree_cover(b.tree, emb, q_unit, cal, max_tokens);
    const std::vector<core::NodeId> ids = selected_ids(cover);
    CHECK(ids.size() == 1 && ids[0] == root,
          "root-over-budget must degenerate to the root as sole representative",
          "root over budget");
    CHECK(cover.token_count == estimate_tokens(b.tree.node(root).text),
          "degenerate cover token_count must equal the root's own tokens", "root over budget");
    CHECK(cover.token_count > max_tokens,
          "degenerate last resort may exceed max_tokens (single forced node)", "root over budget");
    CHECK(is_valid_cover(b.tree, cover), "degenerate root cover must remain a valid cover",
          "root over budget");
}

// -----------------------------------------------------------------------------------
// (k) Public query surface — retrieve() + assemble_context() end-to-end (ADR-0007 R3).
//     A, B, R (internal) with distinct texts; losses pick A's children as below-floor
//     (0.2 < 0.5) and B's as at-floor (1.0). All nodes cost 1 token. With tau=0.5 the
//     quality floor stops before A's leaves (score 0.2 < 0.5), so A stays selected and
//     B's leaves are selected (score 1.0), carrying B. Result {A, b1, b2} at 3 tokens.
// -----------------------------------------------------------------------------------
void run_retrieve_end_to_end() {
    Builder b;
    const core::NodeId root = b.add("root!", /*leaf=*/false, 1.0F);
    const core::NodeId A = b.add("AAA", /*leaf=*/false, 0.2F);  // children below floor
    const core::NodeId B = b.add("BBB", /*leaf=*/false, 1.0F);  // children at floor
    const core::NodeId a1 = b.add("a1", true, 0.0F);
    const core::NodeId a2 = b.add("a2", true, 0.0F);
    const core::NodeId b1 = b.add("b1", true, 0.0F);
    const core::NodeId b2 = b.add("b2", true, 0.0F);
    b.link(A, {a1, a2});
    b.link(B, {b1, b2});
    b.link(root, {A, B});
    b.tree.set_root(root);

    CountingEmbedder emb;
    const core::Calibration cal{/*beta=*/1.0F, /*tau=*/0.5F};

    const core::TreeCover cover =
        core::retrieve(b.tree, emb, cal, "the user's developer tooling?", 100);

    // normalize-once: `embed` must be called exactly once at the start of the query
    // (the traversal only queries `dim()` + stored fidelity/loss).
    CHECK(emb.embed_calls == 1, "retrieve must embed the prompt exactly once", "retrieve e2e");
    CHECK(is_valid_cover(b.tree, cover), "retrieve cover must be a valid cover", "retrieve e2e");
    const std::vector<core::NodeId> ids = selected_ids(cover);
    CHECK(ids.size() == 3 && contains(ids, A) && contains(ids, b1) && contains(ids, b2),
          "expected selected A + B's leaves (quality floor stops before A's leaves)",
          "retrieve e2e");
    CHECK(cover.token_count == 3, "retrieve token_count must be the 3 selected 1-token nodes",
          "retrieve e2e");
    CHECK(cover.token_count <= 100, "retrieve cover must respect the budget", "retrieve e2e");

    const std::string ctx = core::assemble_context(cover, 100);
    const std::size_t pos_a = ctx.find("AAA");
    const std::size_t pos_b1 = ctx.find("b1");
    const std::size_t pos_b2 = ctx.find("b2");
    CHECK(pos_a != std::string::npos && pos_b1 != std::string::npos &&
              pos_b2 != std::string::npos && pos_a < pos_b1 && pos_b1 < pos_b2,
          "assembled context must contain the selected node texts in tree order", "retrieve e2e");

    // Guard ordering: an empty prompt must be rejected BEFORE any embedding happens.
    {
        bool threw = false;
        try {
            (void)core::retrieve(b.tree, emb, cal, "", 100);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        CHECK(threw, "empty prompt must throw std::invalid_argument", "retrieve empty prompt");
        CHECK(emb.embed_calls == 1, "empty prompt must be rejected before embedding",
              "retrieve empty prompt");
    }
}

// -----------------------------------------------------------------------------------
// (l) Budget respected through the public seam: max_tokens=2 selects A and B (each 1
//     token, root carried) but discards every leaf (2+1>2), yielding {A, B} at 2 tokens.
// -----------------------------------------------------------------------------------
void run_retrieve_budget_respected() {
    Builder b;
    const core::NodeId root = b.add("root!", false, 1.0F);
    const core::NodeId A = b.add("AAA", false, 0.2F);
    const core::NodeId B = b.add("BBB", false, 1.0F);
    b.link(A, {b.add("a1", true, 0.0F), b.add("a2", true, 0.0F)});
    b.link(B, {b.add("b1", true, 0.0F), b.add("b2", true, 0.0F)});
    b.link(root, {A, B});
    b.tree.set_root(root);

    const core::Calibration cal{1.0F, 0.5F};
    const core::TreeCover cover = core::retrieve(b.tree, CountingEmbedder{}, cal, "prompt", 2);

    CHECK(is_valid_cover(b.tree, cover), "retrieve(budget=2) cover must remain a valid cover",
          "retrieve budget");
    CHECK(cover.token_count <= 2, "retrieve(budget=2) must respect the budget", "retrieve budget");
    const std::vector<core::NodeId> ids = selected_ids(cover);
    CHECK(ids.size() == 2 && contains(ids, A) && contains(ids, B),
          "budget=2 must select {A, B} (leaves discarded)", "retrieve budget");

    const std::string ctx = core::assemble_context(cover, 2);
    CHECK(ctx.find("AAA") != std::string::npos && ctx.find("BBB") != std::string::npos &&
              ctx.find("AAA") < ctx.find("BBB"),
          "cover context must contain A and B texts in order", "retrieve budget");
}

// -----------------------------------------------------------------------------------
// (m) retrieve() must fail fast on embedder-contract corruptions: a prompt embedding of
//     the wrong dimension, or an empty prompt embedding, both throw std::logic_error.
// -----------------------------------------------------------------------------------
void run_retrieve_dimension_mismatch_throws() {
    Builder b;
    const core::NodeId root = b.add("root!", false, 1.0F);
    b.link(root, {b.add("a1", true, 0.0F), b.add("a2", true, 0.0F)});
    b.tree.set_root(root);
    const core::Calibration cal{1.0F, 0.5F};

    {
        WrongDimEmbedder emb;  // embed() returns kDim but dim() == kDim+1
        bool threw = false;
        try {
            (void)core::retrieve(b.tree, emb, cal, "prompt", 100);
        } catch (const std::logic_error &) {
            threw = true;
        }
        CHECK(threw, "prompt embedding dimension mismatch must throw std::logic_error",
              "retrieve dim mismatch");
    }
    {
        EmptyEmbedder emb;  // embed() returns an empty vector
        bool threw = false;
        try {
            (void)core::retrieve(b.tree, emb, cal, "prompt", 100);
        } catch (const std::logic_error &) {
            threw = true;
        }
        CHECK(threw, "empty prompt embedding must throw std::logic_error", "retrieve empty embed");
    }
}

// -----------------------------------------------------------------------------------
// (n) max_tokens == 0 through the public seam must yield the same empty cover as the
//     direct traversal (preserved locked behavior).
// -----------------------------------------------------------------------------------
void run_retrieve_zero_budget() {
    Builder b;
    const core::NodeId root = b.add("root!", false, 1.0F);
    b.link(root, {b.add("a1", true, 0.0F), b.add("a2", true, 0.0F)});
    b.tree.set_root(root);

    const core::Calibration cal{1.0F, 0.5F};
    const core::TreeCover cover = core::retrieve(b.tree, CountingEmbedder{}, cal, "prompt", 0);
    CHECK(cover.nodes.empty(), "retrieve(max_tokens=0) must yield an empty cover", "retrieve zero");
    CHECK(cover.token_count == 0, "retrieve(max_tokens=0) token_count must be 0", "retrieve zero");
}

// -----------------------------------------------------------------------------------
// (o) assemble_context's fail-fast budget guard: a MULTI-node cover whose token_count
//     exceeds the budget is corrupt (select_tree_cover never produces one) and must
//     throw; the documented degenerate last resort — exactly ONE forced representative
//     over budget — must still assemble.
// -----------------------------------------------------------------------------------
void run_assemble_context_budget_guard() {
    core::Node node_x;  // 1 token, valid address while the cover lives
    node_x.text = "X";
    core::Node node_y;
    node_y.text = "Y";

    {
        core::TreeCover corrupt;
        corrupt.nodes = {{0, &node_x, 0}, {1, &node_y, 1}};
        corrupt.token_count = 999;  // multi-node over-budget cover: corrupt
        bool threw = false;
        try {
            (void)core::assemble_context(corrupt, 5);
        } catch (const std::logic_error &) {
            threw = true;
        }
        CHECK(threw, "multi-node over-budget cover must be rejected with std::logic_error",
              "assemble guard");
    }
    {
        core::TreeCover degenerate;
        degenerate.nodes = {{0, &node_x, 0}};  // single forced representative
        degenerate.token_count = 999;          // the one documented over-budget exception
        bool threw = false;
        std::string ctx;
        try {
            ctx = core::assemble_context(degenerate, 5);
        } catch (const std::logic_error &) {
            threw = true;
        }
        CHECK(!threw, "degenerate single-representative over-budget cover must assemble",
              "assemble guard");
        CHECK(ctx.find('X') != std::string::npos, "degenerate cover must serialize its node text",
              "assemble guard");
    }
}

// -----------------------------------------------------------------------------------
// (o2) assemble_context's faithfulness prefix: each line is tagged [setr_id=N,
//      faithfulness=XX%] after the depth indent. Pure cosine faithfulness
//      (ADR-0003): centroid = emb + fid, cos = dot(emb,centroid)/(‖emb‖·‖centroid‖),
//      faithfulness = round(100·cos) ∈ [−100,100], unknown when r<1e-6.
//      Leaves (empty fidelity) report 100%; r<1e-6 (diverse root) → faithfulness:
//      unknown (no direction to score); an EMPTY own_embedding has no direction,
//      so the tag reads [setr_id=N, faithfulness: unknown] instead.  cos=0 → 0%,
//      cos≈0.95 → 95%, cos=−1 → −100%.
// -----------------------------------------------------------------------------------
void run_assemble_context_faithfulness_prefix() {
    core::Node leaf;
    leaf.text = "hello";
    leaf.own_embedding = core::Embedding{std::vector<float>{1.0F, 0.0F, 0.0F, 0.0F}};
    leaf.fidelity = {};  // empty fidelity → 100%

    core::Node colinear;
    colinear.text = "world";
    colinear.own_embedding = core::Embedding{std::vector<float>{1.0F, 0.0F, 0.0F, 0.0F}};
    colinear.fidelity = {1.0F, 0.0F, 0.0F, 0.0F};  // centroid {2,0,0,0} → cos=1 → 100%

    core::Node orthogonal;
    orthogonal.text = "orthogonal";
    orthogonal.own_embedding = core::Embedding{std::vector<float>{1.0F, 0.0F, 0.0F, 0.0F}};
    orthogonal.fidelity = {-1.0F, 1.0F, 0.0F, 0.0F};  // centroid {0,1,0,0} → cos=0 →0%

    core::Node diverse;
    diverse.text = "diverse";
    diverse.own_embedding = core::Embedding{std::vector<float>{1.0F, 0.0F, 0.0F, 0.0F}};
    diverse.fidelity = {-1.0F, 0.0F, 0.0F, 0.0F};  // centroid {0,0,0,0} → r<eps → unknown

    core::Node empty;
    empty.text = "empty";
    empty.own_embedding = {};  // empty own_embedding → faithfulness cannot be computed
    empty.fidelity = {};

    {
        core::TreeCover cover;
        cover.nodes = {{7, &leaf, 0}};
        cover.token_count = 1;
        const std::string ctx = core::assemble_context(cover, 100);
        CHECK(ctx.find("[setr_id=7, faithfulness=100%] hello") != std::string::npos,
              "leaf (empty fidelity) must report 100% faithfulness", "assemble faithfulness");
    }
    {
        core::TreeCover cover;
        cover.nodes = {{3, &colinear, 0}};
        cover.token_count = 1;
        const std::string ctx = core::assemble_context(cover, 100);
        CHECK(ctx.find("[setr_id=3, faithfulness=100%] world") != std::string::npos,
              "colinear drift (cos=1) must report 100% faithfulness", "assemble faithfulness");
    }
    {
        core::TreeCover cover;
        cover.nodes = {{5, &orthogonal, 0}};
        cover.token_count = 1;
        const std::string ctx = core::assemble_context(cover, 100);
        CHECK(ctx.find("[setr_id=5, faithfulness=0%] orthogonal") != std::string::npos,
              "orthogonal drift (cos=0) must report 0% faithfulness", "assemble faithfulness");
    }
    {
        core::TreeCover cover;
        cover.nodes = {{9, &diverse, 0}};
        cover.token_count = 1;
        const std::string ctx = core::assemble_context(cover, 100);
        CHECK(ctx.find("[setr_id=9, faithfulness: unknown] diverse") != std::string::npos,
              "diverse root (r<eps) must report faithfulness: unknown", "assemble faithfulness");
    }
    {
        core::TreeCover cover;
        cover.nodes = {{7, &empty, 2}};  // depth 2 → two-space indent before the tag
        cover.token_count = 1;
        const std::string ctx = core::assemble_context(cover, 100);
        CHECK(ctx.find("  [setr_id=7, faithfulness: unknown] empty") != std::string::npos,
              "empty own_embedding must report 'faithfulness: unknown' and indent before the tag",
              "assemble faithfulness");
    }
    // Direct helper checks: pure cosine and edge guards.
    {
        const core::Embedding emb{std::vector<float>{1.0F, 0.0F, 0.0F, 0.0F}};
        const std::vector<float> fid_orth{-1.0F, 1.0F, 0.0F, 0.0F};   // cos=0 → 0%
        const std::vector<float> fid_high{0.0F, 0.328F, 0.0F, 0.0F};  // cos≈0.95 → 95%
        CHECK(core::compute_faithfulness(emb, fid_orth) == 0, "cos=0 must be 0% with pure cosine",
              "faithfulness helper");
        CHECK(core::compute_faithfulness(emb, fid_high) == 95,
              "cos≈0.95 must round to 95% with pure cosine", "faithfulness helper");
        CHECK(core::compute_faithfulness(emb, std::vector<float>{}) == 100,
              "empty fidelity (leaf) must be 100%", "faithfulness helper");
        const std::vector<float> fid_zero{-1.0F, 0.0F, 0.0F, 0.0F};  // r<eps
        CHECK(!core::compute_faithfulness(emb, fid_zero).has_value(),
              "r<eps diverse root must be faithfulness: unknown (nullopt)", "faithfulness helper");
        // Explicit nullopt propagation for diverse root
        const auto diverse_faith = core::compute_faithfulness(emb, fid_zero);
        CHECK(!diverse_faith.has_value(), "compute_faithfulness must return nullopt on r<eps",
              "faithfulness helper nullopt");
        // cos 0.95 high and cos -1 negative checks
        const std::vector<float> fid_neg{-2.0F, 0.0F, 0.0F,
                                         0.0F};  // centroid {-1,0,0,0} cos=-1 → -100%
        CHECK(core::compute_faithfulness(emb, fid_neg) == -100,
              "cos=-1 anti-correlated must be -100%", "faithfulness helper negative");
        bool threw = false;
        try {
            const core::Embedding bad_fid{std::vector<float>{1.0F, 0.0F}};
            (void)core::compute_faithfulness(emb, bad_fid);
        } catch (const std::logic_error &) {
            threw = true;
        }
        CHECK(threw, "dimension mismatch must throw std::logic_error", "faithfulness helper");
        // empty emb must throw logic_error ("use unknown tag")
        bool threw_empty = false;
        try {
            const core::Embedding empty_emb{std::vector<float>{}};
            (void)core::compute_faithfulness(empty_emb, fid_orth);
        } catch (const std::logic_error &) {
            threw_empty = true;
        }
        CHECK(threw_empty, "empty own_embedding must throw std::logic_error",
              "faithfulness helper empty emb");
    }
}

// -----------------------------------------------------------------------------------
// (p) Carry model: a parent whose children are ALL selected is carried (hidden from
//     output) while its children appear. root->P->c1,c2, all 1 token, max=10.
//     Heap trace (all scores 1.0): select root (1). Pop P (carries root, delta=0, 1).
//     Pop c1 (2). Pop c2 (carries P, delta=0, 2). Result {c1, c2} at 2 tokens — P is
//     carried and does NOT appear.
// -----------------------------------------------------------------------------------
void run_carry_model() {
    Builder b;
    const core::NodeId root = b.internal(1, 1.0F);
    const core::NodeId P = b.internal(1, 1.0F);
    const core::NodeId c1 = b.leaf(1);
    const core::NodeId c2 = b.leaf(1);
    b.link(P, {c1, c2});
    b.link(root, {P});
    b.tree.set_root(root);

    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{1.0F, std::nullopt};  // no quality floor

    const core::TreeCover cover = core::select_tree_cover(b.tree, emb, q_unit, cal, 10);
    assert_valid_within_budget(b.tree, cover, 10, "carry model");
    const std::vector<core::NodeId> ids = selected_ids(cover);
    CHECK(contains(ids, c1) && contains(ids, c2), "carried parent's children must appear",
          "carry model");
    CHECK(!contains(ids, P), "a carried parent must be hidden from the cover", "carry model");
    CHECK(cover.token_count == 2, "carried parent's tokens must be excluded", "carry model");
}

// -----------------------------------------------------------------------------------
// (p2) Cover order and depth: the cover emits the non-carried selected nodes in tree
//     order, each with its TRUE tree depth. The collection walk prunes unselected
//     subtrees (it only descends into selected nodes), so both properties must survive
//     the pruning. All scores are equal (Builder loss 1.0), so the heap tie-breaks by
//     ascending child id.
// -----------------------------------------------------------------------------------
void run_cover_order_and_depth() {
    // (a) root(1) -> {A(1) -> {p1(1), p2(1)}, W(a 5-token leaf)}, budget 3:
    //     select root (1); A (2); W would cost 2−1+5 = 6 > 3 and is discarded, so the
    //     root is NOT carried; p1 (3) and p2 (which newly carries A, 3) are committed.
    //     Emitted: root(0), p1(2), p2(2) — A is carried and hidden between them.
    {
        Builder b;
        const core::NodeId root = b.internal(1, 1.0F);
        const core::NodeId A = b.internal(1, 1.0F);
        const core::NodeId p1 = b.leaf(1);
        const core::NodeId p2 = b.leaf(1);
        const core::NodeId W = b.leaf(5);
        b.link(root, {A, W});
        b.link(A, {p1, p2});
        b.tree.set_root(root);
        TestEmbedder emb;
        const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
        const core::Calibration cal{1.0F, std::nullopt};

        const core::TreeCover cover = core::select_tree_cover(b.tree, emb, q_unit, cal, 3);
        CHECK(cover.nodes.size() == 3 && cover.nodes[0].id == root && cover.nodes[1].id == p1 &&
                  cover.nodes[2].id == p2,
              "the visible root and the two depth-2 leaves, in tree order (A carried)",
              "cover-order");
        CHECK(cover.nodes[0].depth == 0 && cover.nodes[1].depth == 2 && cover.nodes[2].depth == 2,
              "emitted depths must be the true tree depths (root 0, leaves 2)", "cover-depth");
        CHECK(cover.token_count == 3, "the carried A contributes no tokens", "cover-tokens");

        // Independent depth re-derivation over the arena (never reads the cover).
        std::vector<std::size_t> depth_of(b.tree.size(), 0);
        std::function<void(core::NodeId, std::size_t)> walk = [&](core::NodeId id, std::size_t d) {
            depth_of[id] = d;
            for (const core::NodeId c : b.tree.node(id).child_ids) {
                walk(c, d + 1);
            }
        };
        walk(root, 0);
        bool depths_match = true;
        for (const core::SelectedNode &s : cover.nodes) {
            if (depth_of[s.id] != s.depth) {
                depths_match = false;
            }
        }
        CHECK(depths_match, "every emitted depth must equal the arena's edge distance",
              "cover-depth2");
    }

    // (b) root(1) -> {A(1), B(1)} over 100-token leaves, budget 2: committing B newly
    //     carries the root (both children selected), so the root is hidden and the two
    //     depth-1 children are emitted in tree order.
    {
        Builder b;
        const core::NodeId root = b.internal(1, 1.0F);
        const core::NodeId A = b.internal(1, 1.0F);
        const core::NodeId B = b.internal(1, 1.0F);
        b.link(root, {A, B});
        b.link(A, {b.leaf(100)});
        b.link(B, {b.leaf(100)});
        b.tree.set_root(root);
        TestEmbedder emb;
        const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
        const core::Calibration cal{1.0F, std::nullopt};

        const core::TreeCover cover = core::select_tree_cover(b.tree, emb, q_unit, cal, 2);
        CHECK(cover.nodes.size() == 2 && cover.nodes[0].id == A && cover.nodes[1].id == B,
              "a carried root is hidden and its children stay in tree order", "cover-carried");
        CHECK(cover.nodes[0].depth == 1 && cover.nodes[1].depth == 1,
              "carried-root children keep their true depth", "cover-carried-depth");
    }
}

// -----------------------------------------------------------------------------------
// (q) Tie-break: equal scores select children in child_id ASCENDING order (ADR-0017 §10,
//     Leiden "lowest id wins"). root->A,B,C leaves, all 1 token, max=10.
//     Heap trace: all scores 1.0 -> pop A, B, C in id order. Result {A, B, C}.
// -----------------------------------------------------------------------------------
void run_tie_break() {
    Builder b;
    const core::NodeId root = b.internal(1, 1.0F);
    const core::NodeId A = b.leaf(1);
    const core::NodeId B = b.leaf(1);
    const core::NodeId C = b.leaf(1);
    b.link(root, {A, B, C});
    b.tree.set_root(root);

    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{1.0F, std::nullopt};

    const core::TreeCover cover = core::select_tree_cover(b.tree, emb, q_unit, cal, 10);
    assert_valid_within_budget(b.tree, cover, 10, "tie-break");
    const std::vector<core::NodeId> ids = selected_ids(cover);
    CHECK(ids.size() == 3 && ids[0] == A && ids[1] == B && ids[2] == C,
          "equal scores must tie-break by child_id ascending", "tie-break");
}

// -----------------------------------------------------------------------------------
// (r) Overlap: an ancestor and its descendant BOTH appear (intentional layered detail,
//     ADR-0017 §1). root->P->c1(10),c2(10), max=15. Heap trace: select root (1). Pop P
//     (carries root, delta=0, 1). Pop c1 (delta=10, 11<=15, commit). Pop c2 (would carry
//     P, delta=10-1=9, 11+9=20>15 -> discard). Result {P, c1} at 11 tokens — P (ancestor)
//     and c1 (descendant) coexist because c2 is unselected so P is NOT carried.
// -----------------------------------------------------------------------------------
void run_overlap() {
    Builder b;
    const core::NodeId root = b.internal(1, 1.0F);
    const core::NodeId P = b.internal(1, 1.0F);
    const core::NodeId c1 = b.leaf(10);
    const core::NodeId c2 = b.leaf(10);
    b.link(P, {c1, c2});
    b.link(root, {P});
    b.tree.set_root(root);

    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{1.0F, std::nullopt};

    const core::TreeCover cover = core::select_tree_cover(b.tree, emb, q_unit, cal, 15);
    assert_valid_within_budget(b.tree, cover, 15, "overlap");
    const std::vector<core::NodeId> ids = selected_ids(cover);
    CHECK(contains(ids, P) && contains(ids, c1),
          "ancestor and descendant must coexist (layered detail)", "overlap");
    CHECK(!contains(ids, c2), "the unselected child must not appear", "overlap");
    CHECK(cover.token_count == 11, "token_count = P + c1 = 11", "overlap");
}

// -----------------------------------------------------------------------------------
// (s) Carry-delta with a child SMALLER than its newly-carried parent (ADR-0017 §4
//     underflow regression). root(5)->P(15)->C1(10),C2(10), max=50. Heap trace (all
//     scores = loss(parent) = 1.0, tie-break child_id asc):
//       select root (5). Pop P (root newly carried since P is root's only child;
//       new_result = 5-5+15 = 15; commit P; push C1,C2).
//       Pop C1 (P not carried; new_result = 15+10 = 25 <= 50; commit).
//       Pop C2 (P newly carried; new_result = 25-15+10 = 20 <= 50; commit; P carried).
//     Result {C1, C2} at 20 tokens — P carried and hidden, root carried and hidden.
//     The OLD delta code computed `tokens_ci - tokens(P) = 10 - 15` as unsigned, which
//     UNDERFLOWED to a huge number; the check only survived because `result_tokens +
//     delta` wrapped around (modular arithmetic) to the correct value. The fix makes the
//     carry-aware computation explicit and robust instead of relying on that wraparound.
// -----------------------------------------------------------------------------------
void run_carry_delta_smaller_child() {
    Builder b;
    const core::NodeId root = b.internal(5, 1.0F);  // id 0
    const core::NodeId P = b.internal(15, 1.0F);    // id 1
    const core::NodeId C1 = b.leaf(10);             // id 2
    const core::NodeId C2 = b.leaf(10);             // id 3
    b.link(P, {C1, C2});
    b.link(root, {P});
    b.tree.set_root(root);

    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{1.0F, std::nullopt};  // no quality floor

    const core::TreeCover cover = core::select_tree_cover(b.tree, emb, q_unit, cal, 50);
    assert_valid_within_budget(b.tree, cover, 50, "carry delta smaller child");
    const std::vector<core::NodeId> ids = selected_ids(cover);
    CHECK(contains(ids, C1) && contains(ids, C2),
          "both children must be selected (committing C2 carries P and REDUCES the result)",
          "carry delta smaller child");
    CHECK(!contains(ids, P), "the carried parent P must be hidden from the cover",
          "carry delta smaller child");
    CHECK(cover.token_count == 20, "token_count = C1 + C2 = 20 (P carried and hidden)",
          "carry delta smaller child");
}

// -----------------------------------------------------------------------------------
// (t) Quality floor: with tau set, popping stops when the best remaining heap child
//     scores below tau (ADR-0017 §4). root(loss 1.0)->A,B(loss 0.1); A->a1,a2; B->b1,b2,
//     all 1 token, max=100 (generous — only the floor stops it). A's and B's children
//     score loss(parent)=0.1 < 0.5, so they are never popped. Result {A, B} at 2 tokens.
// -----------------------------------------------------------------------------------
void run_quality_floor() {
    Builder b;
    const core::NodeId root = b.internal(1, 1.0F);
    const core::NodeId A = b.internal(1, 0.1F);
    const core::NodeId B = b.internal(1, 0.1F);
    const core::NodeId a1 = b.leaf(1);
    const core::NodeId a2 = b.leaf(1);
    const core::NodeId b1 = b.leaf(1);
    const core::NodeId b2 = b.leaf(1);
    b.link(A, {a1, a2});
    b.link(B, {b1, b2});
    b.link(root, {A, B});
    b.tree.set_root(root);

    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{1.0F, /*tau=*/0.5F};

    const core::TreeCover cover = core::select_tree_cover(b.tree, emb, q_unit, cal, 100);
    assert_valid_within_budget(b.tree, cover, 100, "quality floor");
    const std::vector<core::NodeId> ids = selected_ids(cover);
    CHECK(contains(ids, A) && contains(ids, B), "A and B (score 1.0 >= 0.5) must be selected",
          "quality floor");
    CHECK(!contains(ids, a1) && !contains(ids, a2) && !contains(ids, b1) && !contains(ids, b2),
          "below-floor children (score 0.1 < 0.5) must not be selected", "quality floor");
    CHECK(cover.token_count == 2, "quality floor stops at {A, B} at 2 tokens", "quality floor");
}

// -----------------------------------------------------------------------------------
// (u) compute_subtree_depths: the whole-tree post-order depth pass must fill every
//     node's subtree_depth as max root-to-leaf path below it in edges — leaves 0,
//     parents of leaves 1, a 3-level chain root 2, and a node with children of
//     different depths takes the max+1. Empty tree is a no-op; a non-leaf node
//     without children is a malformed tree and must fail fast.
// -----------------------------------------------------------------------------------
void run_compute_subtree_depths() {
    Builder b;
    // 0: root -> {1, 4, 6, 9}; 1: A -> {2, 3} leaves; 4: 2-level chain -> {5};
    // 6: 3-level chain -> 7 -> 8; 9: mixed-depth node -> {10 (leaf), 11 -> 12}.
    const core::NodeId root = b.internal(1, 1.0F);              // id 0
    const core::NodeId A = b.internal(1, 1.0F);                 // id 1
    const core::NodeId a1 = b.leaf(1);                          // id 2
    const core::NodeId a2 = b.leaf(1);                          // id 3
    const core::NodeId two_level_root = b.internal(1, 1.0F);    // id 4
    const core::NodeId two_level_leaf = b.leaf(1);              // id 5
    const core::NodeId three_level_root = b.internal(1, 1.0F);  // id 6
    const core::NodeId three_level_mid = b.internal(1, 1.0F);   // id 7
    const core::NodeId three_level_leaf = b.leaf(1);            // id 8
    const core::NodeId mixed = b.internal(1, 1.0F);             // id 9
    const core::NodeId mixed_leaf = b.leaf(1);                  // id 10
    const core::NodeId mixed_chain = b.internal(1, 1.0F);       // id 11
    const core::NodeId mixed_chain_leaf = b.leaf(1);            // id 12

    b.link(A, {a1, a2});
    b.link(two_level_root, {two_level_leaf});
    b.link(three_level_root, {three_level_mid});
    b.link(three_level_mid, {three_level_leaf});
    b.link(mixed, {mixed_leaf, mixed_chain});
    b.link(mixed_chain, {mixed_chain_leaf});
    b.link(root, {A, two_level_root, three_level_root, mixed});
    b.tree.set_root(root);

    core::compute_subtree_depths(b.tree);

    struct DepthExpect {
        core::NodeId id;
        std::uint32_t expected;
    };
    const std::array<DepthExpect, 13> kExpect = {
        DepthExpect{root, 3},  // max(1, 1, 2, 2) + 1
        DepthExpect{A, 1},
        DepthExpect{a1, 0},
        DepthExpect{a2, 0},  // parent of leaves / leaves
        DepthExpect{two_level_root, 1},
        DepthExpect{two_level_leaf, 0},
        DepthExpect{three_level_root, 2},
        DepthExpect{three_level_mid, 1},
        DepthExpect{three_level_leaf, 0},
        DepthExpect{mixed, 2},  // children of depths 0 (leaf) and 1 (chain)
        DepthExpect{mixed_leaf, 0},
        DepthExpect{mixed_chain, 1},
        DepthExpect{mixed_chain_leaf, 0},
    };
    for (const auto &[id, expected] : kExpect) {
        CHECK(b.tree.node(id).subtree_depth == expected,
              "subtree_depth must equal the max root-to-leaf path below the node",
              ("compute_subtree_depths [id=" + std::to_string(id) + "]").c_str());
    }

    // An empty arena has no root to walk: must be a silent no-op.
    {
        core::Tree empty;
        bool threw = false;
        try {
            core::compute_subtree_depths(empty);
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(!threw, "empty tree must be a silent no-op", "compute_subtree_depths empty");
    }

    // A non-leaf node without children is a malformed tree: fail fast.
    {
        Builder malformed;
        const core::NodeId bad = malformed.internal(1, 1.0F);  // internal, no children
        malformed.tree.set_root(bad);
        bool threw = false;
        try {
            core::compute_subtree_depths(malformed.tree);
        } catch (const std::logic_error &) {
            threw = true;
        }
        CHECK(threw, "an internal node without children must throw std::logic_error",
              "compute_subtree_depths malformed");
    }
}

// -----------------------------------------------------------------------------------
// (v) compute_subtree_fidelity_loss: the subtree-scoped DP must reproduce the
// canonical whole-tree pass bit-exactly over P's subtree (and leave nodes outside
// it untouched), the wrapper at the root must equal compute_fidelity_loss
// bit-exactly, and the guard cases fail fast (nonexistent id -> std::out_of_range,
// d_emb == 0 -> std::invalid_argument). The wrapper has no empty-tree special case:
// the id lookup on an empty arena propagates std::out_of_range as-is.
// -----------------------------------------------------------------------------------

// A DP-consistent 8-node arena (2-dim embeddings) mirroring the maintain fixtures:
//   root(0, {0,0}) -> A(1, {-10,0}) -> a1(2, {-9,0}), a2(3, {-11,0})
//                     B(4, {10,0})  -> b1(5, {9,0}), b2(6, {11,0}), b3(7, {10,2})
// Every node carries a set own_embedding so the stored-state DP (design decision
// (B)) can run; B (id 4) is the non-root internal node with >= 2 children the
// wrapper tests target.
constexpr std::size_t kFidelityNodes = 8;

core::Tree make_fidelity_tree() {
    core::Tree t;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = core::Embedding{std::vector<float>{0.0F, 0.0F}};
    t.add_node(std::move(root));

    core::Node a;
    a.text = "A";
    a.is_leaf = false;
    a.own_embedding = core::Embedding{std::vector<float>{-10.0F, 0.0F}};
    t.add_node(std::move(a));
    core::Node a1;
    a1.text = "a1";
    a1.is_leaf = true;
    a1.own_embedding = core::Embedding{std::vector<float>{-9.0F, 0.0F}};
    t.add_node(std::move(a1));
    core::Node a2;
    a2.text = "a2";
    a2.is_leaf = true;
    a2.own_embedding = core::Embedding{std::vector<float>{-11.0F, 0.0F}};
    t.add_node(std::move(a2));

    core::Node b;
    b.text = "B";
    b.is_leaf = false;
    b.own_embedding = core::Embedding{std::vector<float>{10.0F, 0.0F}};
    t.add_node(std::move(b));
    core::Node b1;
    b1.text = "b1";
    b1.is_leaf = true;
    b1.own_embedding = core::Embedding{std::vector<float>{9.0F, 0.0F}};
    t.add_node(std::move(b1));
    core::Node b2;
    b2.text = "b2";
    b2.is_leaf = true;
    b2.own_embedding = core::Embedding{std::vector<float>{11.0F, 0.0F}};
    t.add_node(std::move(b2));
    core::Node b3;
    b3.text = "b3";
    b3.is_leaf = true;
    b3.own_embedding = core::Embedding{std::vector<float>{10.0F, 2.0F}};
    t.add_node(std::move(b3));

    t.node(0).child_ids = {1, 4};
    t.node(1).child_ids = {2, 3};
    t.node(4).child_ids = {5, 6, 7};

    t.set_root(0);
    return t;
}

void run_compute_subtree_fidelity_loss() {
    // (a) Subtree pass at a non-root internal node with >= 2 children (P = B, id 4):
    //     after running the canonical whole-tree pass on both copies and then the
    //     subtree pass on one, EVERY node must be bit-identical — B's subtree is
    //     recomputed by the same recurrence in the same order, and nodes outside it
    //     are untouched.
    {
        core::Tree whole = make_fidelity_tree();
        core::Tree subtree = make_fidelity_tree();
        core::compute_fidelity_loss(whole, 2);
        core::compute_fidelity_loss(subtree, 2);
        core::compute_subtree_fidelity_loss(subtree, /*id=*/4, 2);
        for (core::NodeId i = 0; i < kFidelityNodes; ++i) {
            CHECK(subtree.node(i).fidelity == whole.node(i).fidelity,
                  "subtree pass must reproduce the whole-tree fidelity bit-exactly",
                  ("subtree-fidelity [id=" + std::to_string(i) + "]").c_str());
            CHECK(subtree.node(i).loss == whole.node(i).loss,
                  "subtree pass must reproduce the whole-tree loss bit-exactly",
                  ("subtree-fidelity [id=" + std::to_string(i) + "]").c_str());
        }
    }

    // (b) The wrapper at the root must be bit-identical to compute_fidelity_loss
    //     over the whole tree (same float operation order).
    {
        core::Tree whole = make_fidelity_tree();
        core::Tree rooted = make_fidelity_tree();
        core::compute_fidelity_loss(whole, 2);
        core::compute_subtree_fidelity_loss(rooted, rooted.root(), 2);
        for (core::NodeId i = 0; i < kFidelityNodes; ++i) {
            CHECK(rooted.node(i).fidelity == whole.node(i).fidelity,
                  "wrapper at root must equal compute_fidelity_loss bit-exactly "
                  "(fidelity)",
                  ("root-subtree-fidelity [id=" + std::to_string(i) + "]").c_str());
            CHECK(rooted.node(i).loss == whole.node(i).loss,
                  "wrapper at root must equal compute_fidelity_loss bit-exactly "
                  "(loss)",
                  ("root-subtree-fidelity [id=" + std::to_string(i) + "]").c_str());
        }
    }

    // (c) A nonexistent id throws std::out_of_range — on a populated arena and on
    //     an empty one (the wrapper has no empty-tree special case; the id lookup
    //     propagates).
    {
        core::Tree tree = make_fidelity_tree();
        bool threw = false;
        try {
            core::compute_subtree_fidelity_loss(tree, /*id=*/99, 2);
        } catch (const std::out_of_range &) {
            threw = true;
        }
        CHECK(threw, "a nonexistent id must throw std::out_of_range",
              "subtree-fidelity missing id");
    }
    {
        core::Tree empty;
        bool threw = false;
        try {
            core::compute_subtree_fidelity_loss(empty, 0, 2);
        } catch (const std::out_of_range &) {
            threw = true;
        }
        CHECK(threw,
              "an empty arena must propagate std::out_of_range from the id "
              "lookup",
              "subtree-fidelity empty tree");
    }

    // (d) d_emb == 0 throws std::invalid_argument (mirrors compute_fidelity_loss).
    {
        core::Tree tree = make_fidelity_tree();
        bool threw = false;
        try {
            core::compute_subtree_fidelity_loss(tree, 4, 0);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        CHECK(threw, "d_emb == 0 must throw std::invalid_argument", "subtree-fidelity d_emb zero");
    }
}

// -----------------------------------------------------------------------------------
// (v2) Spherical fidelity recurrence (Resolution A): each internal node's fidelity
// is measured against the unit consensus m̂ = m/‖m‖ of its children's emb+fid, so a
// summary aligned with the consensus has zero fidelity and loss = dispersion +
// mean child loss, where dispersion = max(0, 1 − ‖m‖). Hand-computed 2-dim
// expectations; the degenerate ‖m‖ < 1e-6 case (symmetric cancellation) must stay
// finite with m̂ = 0.
// -----------------------------------------------------------------------------------

// A 3-node consensus tree: root P (internal, emb `parent_emb`) with two leaves
// (emb `leaf_emb1` / `leaf_emb2`) — the minimal arena exercising the recurrence.
core::Tree make_consensus_tree(std::vector<float> parent_emb, std::vector<float> leaf_emb1,
                               std::vector<float> leaf_emb2) {
    core::Tree t;
    core::Node parent;
    parent.text = "P";
    parent.is_leaf = false;
    parent.own_embedding = core::Embedding{std::move(parent_emb)};
    t.add_node(std::move(parent));

    core::Node l1;
    l1.text = "l1";
    l1.is_leaf = true;
    l1.own_embedding = core::Embedding{std::move(leaf_emb1)};
    t.add_node(std::move(l1));

    core::Node l2;
    l2.text = "l2";
    l2.is_leaf = true;
    l2.own_embedding = core::Embedding{std::move(leaf_emb2)};
    t.add_node(std::move(l2));

    t.node(0).child_ids = {1, 2};
    t.set_root(0);
    return t;
}

void run_spherical_fidelity_recurrence() {
    // (1) Reachable zero: m = {0.75, 0.4330127} → ‖m‖ = 0.8660254, m̂ = {0.8660254, 0.5}
    //     equals the parent embedding, so fidelity ≈ {0, 0} and loss = 1 − ‖m‖.
    {
        core::Tree t = make_consensus_tree(/*parent_emb=*/{0.8660254F, 0.5F},
                                           /*leaf_emb1=*/{1.0F, 0.0F},
                                           /*leaf_emb2=*/{0.5F, 0.8660254F});
        core::compute_fidelity_loss(t, 2);
        CHECK(floats_approx(t.node(0).fidelity, {0.0F, 0.0F}),
              "fidelity must be ~0 when the parent embedding equals the unit consensus",
              "spherical fidelity reachable zero");
        CHECK(std::fabs(static_cast<double>(t.node(0).loss) - 0.1339746) <= kTol,
              "loss must be 1 − ‖m‖ = 0.1339746 (fidelity 0, dispersion only)",
              "spherical fidelity reachable zero");
    }

    // (2) Misaligned: parent embedding is −m̂, so fidelity = m̂ − (−m̂) = 2·m̂ and
    //     loss = ‖2·m̂‖ + dispersion = 2 + 0.1339746.
    {
        core::Tree t = make_consensus_tree(/*parent_emb=*/{-0.8660254F, -0.5F},
                                           /*leaf_emb1=*/{1.0F, 0.0F},
                                           /*leaf_emb2=*/{0.5F, 0.8660254F});
        core::compute_fidelity_loss(t, 2);
        CHECK(floats_approx(t.node(0).fidelity, {1.7320508F, 1.0F}),
              "anti-aligned parent embedding must give fidelity 2·m̂ = {1.7320508, 1}",
              "spherical fidelity misaligned");
        CHECK(std::fabs(static_cast<double>(t.node(0).loss) - 2.1339746) <= kTol,
              "loss must be ‖fidelity‖ 2 + dispersion 0.1339746", "spherical fidelity misaligned");
    }

    // (3) Identical children: m = {1, 0} is already unit, aligned parent → fidelity
    //     ≈ 0 and loss ≈ 0.
    {
        core::Tree t = make_consensus_tree(/*parent_emb=*/{1.0F, 0.0F},
                                           /*leaf_emb1=*/{1.0F, 0.0F},
                                           /*leaf_emb2=*/{1.0F, 0.0F});
        core::compute_fidelity_loss(t, 2);
        CHECK(floats_approx(t.node(0).fidelity, {0.0F, 0.0F}),
              "identical children aligned with the parent must give zero fidelity",
              "spherical fidelity identical children");
        CHECK(std::fabs(static_cast<double>(t.node(0).loss)) <= kTol,
              "identical children aligned with the parent must give zero loss",
              "spherical fidelity identical children");
    }

    // (4) Degenerate: m = {0, 0} (symmetric cancellation) → m̂ = 0, so fidelity =
    //     −emb = {0, −1}, ‖fidelity‖ = 1, dispersion = 1, loss = 2 — finite, no NaN.
    {
        core::Tree t = make_consensus_tree(/*parent_emb=*/{0.0F, 1.0F},
                                           /*leaf_emb1=*/{1.0F, 0.0F},
                                           /*leaf_emb2=*/{-1.0F, 0.0F});
        core::compute_fidelity_loss(t, 2);
        CHECK(floats_approx(t.node(0).fidelity, {0.0F, -1.0F}),
              "cancelled consensus (m̂ = 0) must give fidelity −emb = {0, −1}",
              "spherical fidelity degenerate");
        CHECK(std::fabs(static_cast<double>(t.node(0).loss) - 2.0) <= kTol,
              "cancelled consensus must give loss 2 = ‖fidelity‖ 1 + dispersion 1",
              "spherical fidelity degenerate");
        CHECK(std::isfinite(t.node(0).loss) && std::isfinite(t.node(0).fidelity[0]) &&
                  std::isfinite(t.node(0).fidelity[1]),
              "degenerate cancellation must stay finite (no NaN/inf)",
              "spherical fidelity degenerate");
    }

    // (5) Additivity through depth: two internal children, each identical to case
    //     (1) (child fidelity ≈ 0, child loss ≈ 0.1339746). Both children share the
    //     same consensus direction, so the root's m = {0.8660254, 0.5} is unit →
    //     root fidelity ≈ 0 and root loss = mean child loss ≈ 0.1339746.
    {
        core::Tree t;
        core::Node root;
        root.text = "R";
        root.is_leaf = false;
        root.own_embedding = core::Embedding{std::vector<float>{0.8660254F, 0.5F}};
        t.add_node(std::move(root));  // id 0
        core::Node c1;
        c1.text = "c1";
        c1.is_leaf = false;
        c1.own_embedding = core::Embedding{std::vector<float>{0.8660254F, 0.5F}};
        t.add_node(std::move(c1));  // id 1
        core::Node c1l1;
        c1l1.text = "c1l1";
        c1l1.is_leaf = true;
        c1l1.own_embedding = core::Embedding{std::vector<float>{1.0F, 0.0F}};
        t.add_node(std::move(c1l1));  // id 2
        core::Node c1l2;
        c1l2.text = "c1l2";
        c1l2.is_leaf = true;
        c1l2.own_embedding = core::Embedding{std::vector<float>{0.5F, 0.8660254F}};
        t.add_node(std::move(c1l2));  // id 3
        core::Node c2;
        c2.text = "c2";
        c2.is_leaf = false;
        c2.own_embedding = core::Embedding{std::vector<float>{0.8660254F, 0.5F}};
        t.add_node(std::move(c2));  // id 4
        core::Node c2l1;
        c2l1.text = "c2l1";
        c2l1.is_leaf = true;
        c2l1.own_embedding = core::Embedding{std::vector<float>{1.0F, 0.0F}};
        t.add_node(std::move(c2l1));  // id 5
        core::Node c2l2;
        c2l2.text = "c2l2";
        c2l2.is_leaf = true;
        c2l2.own_embedding = core::Embedding{std::vector<float>{0.5F, 0.8660254F}};
        t.add_node(std::move(c2l2));  // id 6

        t.node(1).child_ids = {2, 3};
        t.node(4).child_ids = {5, 6};
        t.node(0).child_ids = {1, 4};
        t.set_root(0);

        core::compute_fidelity_loss(t, 2);
        CHECK(floats_approx(t.node(1).fidelity, {0.0F, 0.0F}) &&
                  std::fabs(static_cast<double>(t.node(1).loss) - 0.1339746) <= kTol &&
                  floats_approx(t.node(4).fidelity, {0.0F, 0.0F}) &&
                  std::fabs(static_cast<double>(t.node(4).loss) - 0.1339746) <= kTol,
              "each child must reproduce the case-(1) zero-fidelity/0.1339746-loss",
              "spherical fidelity depth");
        CHECK(floats_approx(t.node(0).fidelity, {0.0F, 0.0F}),
              "root with two identical unit consensuses must have zero fidelity",
              "spherical fidelity depth");
        CHECK(std::fabs(static_cast<double>(t.node(0).loss) - 0.1339746) <= kTol,
              "root loss must be the mean child loss ≈ 0.1339746", "spherical fidelity depth");
    }

    // (6) Leaves keep empty fidelity and loss 0 (PERF 5).
    {
        core::Tree t = make_consensus_tree(/*parent_emb=*/{0.8660254F, 0.5F},
                                           /*leaf_emb1=*/{1.0F, 0.0F},
                                           /*leaf_emb2=*/{0.5F, 0.8660254F});
        core::compute_fidelity_loss(t, 2);
        CHECK(t.node(1).fidelity.empty() && t.node(1).loss == 0.0F,
              "leaves must keep empty fidelity and zero loss", "spherical fidelity leaves");
        CHECK(t.node(2).fidelity.empty() && t.node(2).loss == 0.0F,
              "leaves must keep empty fidelity and zero loss", "spherical fidelity leaves");
    }
}

// -----------------------------------------------------------------------------------
// (w) Arena metrics: Tree hands out ids from a monotonic counter (add_node returns
//     the id it handed out) and maintains leaf/internal counts incrementally, so
//     size(), max_id(), leaf_count() and internal_count() are all O(1) — the
//     replacements for the old exception-probing node_count helpers.
// -----------------------------------------------------------------------------------
void run_tree_arena_metrics() {
    {
        const core::Tree empty;
        CHECK(empty.size() == 0, "an empty arena must have size 0", "tree arena metrics");
        CHECK(empty.max_id() == 0, "an empty arena must have max_id 0", "tree arena metrics");
        CHECK(empty.leaf_count() == 0, "an empty arena must have leaf_count 0",
              "tree arena metrics");
        CHECK(empty.internal_count() == 0, "an empty arena must have internal_count 0",
              "tree arena metrics");
    }
    {
        core::Tree t;
        std::size_t leaves = 0;
        std::size_t internals = 0;
        for (core::NodeId i = 0; i < 5; ++i) {
            CHECK(t.size() == i, "size() must equal the number of nodes added so far",
                  "tree arena metrics");
            core::Node n;
            n.text = "node";
            n.is_leaf = (i % 2 == 0);
            CHECK(t.add_node(std::move(n)) == static_cast<core::NodeId>(i),
                  "add_node must hand out the next monotonic id", "tree arena metrics");
            if (i % 2 == 0) {
                ++leaves;
            } else {
                ++internals;
            }
            CHECK(t.max_id() == i, "max_id() must equal the just-handed-out id",
                  "tree arena metrics");
            CHECK(t.leaf_count() == leaves, "leaf_count() must track leaves added so far",
                  "tree arena metrics");
            CHECK(t.internal_count() == internals,
                  "internal_count() must track internals added so far", "tree arena metrics");
        }
        CHECK(t.size() == 5, "size() must count the 5 added nodes", "tree arena metrics");
        CHECK(t.max_id() == 4, "max_id() must be the last handed-out id (4)", "tree arena metrics");
        CHECK(t.leaf_count() + t.internal_count() == t.size(),
              "leaf_count() + internal_count() must equal size()", "tree arena metrics");
    }
}

}  // namespace

int main() {
    run_aggregate_overflow_repro();
    run_frame_collapse_to_x_continues_sibling();
    run_original_counterexample();
    run_budget_spread();
    run_zero_budget();
    run_exact_fit_allowed();
    run_zero_loss_baseline();
    run_per_level_loss_term();
    run_dimension_mismatch_throws();
    run_empty_tree();
    run_root_over_budget();
    run_retrieve_end_to_end();
    run_retrieve_budget_respected();
    run_retrieve_dimension_mismatch_throws();
    run_retrieve_zero_budget();
    run_assemble_context_budget_guard();
    run_assemble_context_faithfulness_prefix();
    run_carry_model();
    run_cover_order_and_depth();
    run_tie_break();
    run_overlap();
    run_carry_delta_smaller_child();
    run_quality_floor();
    run_compute_subtree_depths();
    run_compute_subtree_fidelity_loss();
    run_spherical_fidelity_recurrence();
    run_tree_arena_metrics();

    if (g_failures == 0) {
        std::printf("setr-core-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-core-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
