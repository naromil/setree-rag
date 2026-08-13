// Regression + structural tests for the tree-cut algorithm (Major #2).
//
// Zero-dependency assert-based harness: no third-party framework. Each `run_*`
// function builds a tree in code (explicit fidelity/loss + a minimal fixed-dim
// embedder) and asserts real programmatic properties — valid antichain, budget
// bound, exact-fit semantics, NaN/inf-freedom, dimension-mismatch fail-fast.
//
// Capability is driven entirely through `Node.loss` (fidelity = zeros(kDim) for
// every node): with tau=.5, beta=1, loss_baseline=1 the score equals `loss`, so
//   loss >= 0.5  -> not capable (descent into children)
//   loss <  0.5  -> capable (selected, halt descent)
// Leaves are always selected regardless.
//
// Token cost = max(1, text.size()/4); use exactly 4*N 'x' chars for N tokens.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "setr/core/capability.hpp"
#include "setr/core/context.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/embedding.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/query.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_cut.hpp"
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

constexpr std::size_t kDim = 4;  // ambient embedder dim (matches layout)
constexpr std::array<std::size_t, 10> kBudgets{1, 2, 3, 5, 10, 20, 50, 100, 200, 1000};

// A minimal fixed-dim embedder. On the query path `select_tree_cut` only queries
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
// since select_tree_cut only reads `dim()` and the stored fidelity/loss.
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
// `cut.token_count`, so it is deliberately re-derived here, not shared).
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

    // A not-capable internal node costing `tokens` tokens.
    core::NodeId internal(std::size_t tokens, float loss) {
        return add(std::string(4 * tokens, 'i'), /*leaf=*/false, loss);
    }
    // A leaf costing `tokens` tokens (never capable by definition).
    core::NodeId leaf(std::size_t tokens) {
        return add(std::string(4 * tokens, 'l'), /*leaf=*/true, 0.0F);
    }
};

// Every root-to-leaf path must contain exactly one selected node (ADR-0002 §2), and
// `token_count` must equal the sum of the selected nodes' token costs.
bool is_valid_antichain(const core::Tree &tree, const core::TreeCut &cut) {
    if (cut.nodes.empty()) {
        return false;
    }
    std::unordered_set<core::NodeId> selected;
    std::size_t sum = 0;
    for (const core::SelectedNode &s : cut.nodes) {
        selected.insert(s.id);
        sum += estimate_tokens(s.node->text);
    }
    if (sum != cut.token_count) {
        return false;
    }
    std::function<bool(core::NodeId, std::size_t)> check = [&](core::NodeId id,
                                                               std::size_t count) -> bool {
        count += (selected.count(id) ? 1u : 0u);
        const std::vector<core::NodeId> kids = tree.children(id);
        if (kids.empty()) {
            return count == 1;  // leaf must be covered by exactly one selected ancestor/self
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

std::vector<core::NodeId> selected_ids(const core::TreeCut &cut) {
    std::vector<core::NodeId> ids;
    ids.reserve(cut.nodes.size());
    for (const core::SelectedNode &s : cut.nodes) {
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

void assert_valid_within_budget(const core::Tree &tree, const core::TreeCut &cut,
                                std::size_t max_tokens, const char *tag) {
    CHECK(cut.token_count <= max_tokens, "token_count must not exceed budget",
          ("[" + std::string(tag) + " max=" + std::to_string(max_tokens)).c_str());
    CHECK(is_valid_antichain(tree, cut), "cut must be a valid every-leaf-represented antichain",
          ("[" + std::string(tag) + " max=" + std::to_string(max_tokens)).c_str());
}

// -----------------------------------------------------------------------------------
// (a) Major #1 — aggregate-overflow repro: Root(not-cap)->X,Y; X->R,S; R->r1,r2;
//     S->s1,s2; Y->y1,y2; leaves 10, internals 5, max=12. Must yield a valid
//     antichain with token_count <= 12 (not the over-budget {R,S,Y} at 15).
// -----------------------------------------------------------------------------------
void run_aggregate_overflow_repro() {
    Builder b;
    const core::NodeId root = b.internal(5, 1.0F);  // id 0, not capable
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
    const core::Calibration cal{/*beta=*/1.0F, /*tau=*/0.5F, /*loss_baseline=*/1.0F};

    const core::TreeCut cut = core::select_tree_cut(b.tree, emb, q_unit, cal, 12);
    assert_valid_within_budget(b.tree, cut, 12, "aggregate-overflow repro");
}

// -----------------------------------------------------------------------------------
// Frame-level collapse to {X} + continue to later sibling. X's frame overflows on the
// aggregate of its two 7-token children (7+7>12), so the WHOLE X frame must collapse
// to {X}=5 — NOT per-leaf {A,B} at 14 — then traversal continues to sibling Y, which
// collapses to {Y}=5. Result {X,Y} at 10 <= 12.
// -----------------------------------------------------------------------------------
void run_frame_collapse_to_x_continues_sibling() {
    Builder b;
    const core::NodeId root = b.internal(5, 1.0F);  // id 0, not capable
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
    const core::Calibration cal{1.0F, 0.5F, 1.0F};

    const core::TreeCut cut = core::select_tree_cut(b.tree, emb, q_unit, cal, 12);
    assert_valid_within_budget(b.tree, cut, 12, "frame collapse to X");
    CHECK(cut.token_count == 10, "X-frame collapse must produce {X,Y} at 10 tokens",
          "frame collapse to X");
    const std::vector<core::NodeId> ids = selected_ids(cut);
    CHECK(ids.size() == 2 && contains(ids, X) && contains(ids, Y),
          "expected {X, Y} as the selected representatives", "frame collapse to X");
}

// -----------------------------------------------------------------------------------
// (b) Original reviewer counterexample: Root(not-cap)->A,B; A->a1(10),a2(10);
//     B->b1(40),b2(10); max=50. Must yield {a1, a2, B} (a1/a2 preserved, B collapsed),
//     NOT the whole subtree or an over-budget cut.
// -----------------------------------------------------------------------------------
void run_original_counterexample() {
    Builder b;
    const core::NodeId root = b.internal(5, 1.0F);  // not capable
    const core::NodeId A = b.internal(5, 1.0F);     // not capable
    const core::NodeId B = b.internal(5, 1.0F);     // not capable
    const core::NodeId a1 = b.leaf(10);
    const core::NodeId a2 = b.leaf(10);
    const core::NodeId b1 = b.leaf(40);
    const core::NodeId b2 = b.leaf(10);
    b.link(A, {a1, a2});
    b.link(B, {b1, b2});
    b.link(root, {A, B});
    b.tree.set_root(root);

    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{1.0F, 0.5F, 1.0F};

    const core::TreeCut cut = core::select_tree_cut(b.tree, emb, q_unit, cal, 50);
    assert_valid_within_budget(b.tree, cut, 50, "original counterexample {a1,a2,B}");
    const std::vector<core::NodeId> ids = selected_ids(cut);
    CHECK(ids.size() == 3 && contains(ids, a1) && contains(ids, a2) && contains(ids, B),
          "expected exactly {a1, a2, B}", "original counterexample {a1,a2,B}");
    CHECK(cut.token_count == 10 + 10 + 5, "token_count = a1+a2+B = 25",
          "original counterexample {a1,a2,B}");
}

// -----------------------------------------------------------------------------------
// (c) Budget spread {1,2,3,5,10,20,50,100,200,1000}: valid antichain + token_count<=max
//     for wide / deep / single-node / overflow-with-prior-siblings trees. All nodes are
//     1 token so the root always fits and `<=max` is asserted at every budget (>=1).
// -----------------------------------------------------------------------------------
void run_budget_spread() {
    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{1.0F, 0.5F, 1.0F};

    // --- wide: root -> 10 not-capable children, each -> 5 leaves. ---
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
        const core::TreeCut cut = core::select_tree_cut(b.tree, emb, q_unit, cal, budget);
        assert_valid_within_budget(b.tree, cut, budget, "wide");
    }

    // --- deep: root -> A1 -> A2 -> ... -> A6 -> leaf (all not-capable). ---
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
        const core::TreeCut cut = core::select_tree_cut(b.tree, emb, q_unit, cal, budget);
        assert_valid_within_budget(b.tree, cut, budget, "deep");
    }

    // --- single node (root is a leaf). ---
    for (std::size_t budget : kBudgets) {
        Builder b;
        const core::NodeId root = b.leaf(1);
        b.tree.set_root(root);
        const core::TreeCut cut = core::select_tree_cut(b.tree, emb, q_unit, cal, budget);
        assert_valid_within_budget(b.tree, cut, budget, "single-node");
        const std::vector<core::NodeId> ids = selected_ids(cut);
        CHECK(ids.size() == 1 && ids[0] == root, "single-node cut must be the root", "single-node");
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
        const core::TreeCut cut = core::select_tree_cut(b.tree, emb, q_unit, cal, budget);
        assert_valid_within_budget(b.tree, cut, budget, "overflow-with-prior-siblings");
    }
}

// -----------------------------------------------------------------------------------
// (d) max_tokens == 0 -> empty (degenerate, non-antichain) cut.
// -----------------------------------------------------------------------------------
void run_zero_budget() {
    Builder b;
    const core::NodeId root = b.internal(1, 1.0F);
    b.link(root, {b.leaf(1), b.leaf(1)});
    b.tree.set_root(root);

    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{1.0F, 0.5F, 1.0F};
    const core::TreeCut cut = core::select_tree_cut(b.tree, emb, q_unit, cal, 0);
    CHECK(cut.nodes.empty(), "max_tokens==0 must yield an empty cut", "zero budget");
    CHECK(cut.token_count == 0, "empty cut token_count must be 0", "zero budget");
}

// -----------------------------------------------------------------------------------
// (e) Exact-fit is allowed (strict `>`): a leaf of exactly max tokens selects; an
//     exact-fit internal selection is not treated as an overflow.
// -----------------------------------------------------------------------------------
void run_exact_fit_allowed() {
    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{1.0F, 0.5F, 1.0F};

    // root is not-capable; a single 10-token leaf with max=10 must be selected (10==10).
    {
        Builder b;
        const core::NodeId root = b.internal(5, 1.0F);
        const core::NodeId leaf10 = b.leaf(10);
        b.link(root, {leaf10});
        b.tree.set_root(root);
        const core::TreeCut cut = core::select_tree_cut(b.tree, emb, q_unit, cal, 10);
        assert_valid_within_budget(b.tree, cut, 10, "exact fit leaf");
        CHECK(cut.token_count == 10, "exact fit (10==10) must select the leaf, not overflow",
              "exact fit leaf");
        CHECK(contains(selected_ids(cut), leaf10), "exact-fit leaf must be selected",
              "exact fit leaf");
    }

    // Strict `>`: two 10-token leaves with max=10. First selects (10==10), the second
    // would make 20>10 -> overflow -> the root frame collapses (not both leaves).
    {
        Builder b;
        const core::NodeId root = b.internal(5, 1.0F);
        const core::NodeId l1 = b.leaf(10);
        const core::NodeId l2 = b.leaf(10);
        b.link(root, {l1, l2});
        b.tree.set_root(root);
        const core::TreeCut cut = core::select_tree_cut(b.tree, emb, q_unit, cal, 10);
        assert_valid_within_budget(b.tree, cut, 10, "strict overflow");
        const std::vector<core::NodeId> ids = selected_ids(cut);
        CHECK(!(contains(ids, l1) && contains(ids, l2)),
              "strict `>` overflow must not select both 10-token leaves at max=10",
              "strict overflow");
    }
}

// -----------------------------------------------------------------------------------
// (f) loss_baseline == 0 must not produce NaN/inf capability (ADR-0006 §1 guard):
//     the loss term degrades to 0 and every score stays finite.
// -----------------------------------------------------------------------------------
void run_loss_baseline_zero() {
    Builder b;
    const core::NodeId root = b.internal(5, 1.0F);  // loss > 0, but baseline is 0
    b.link(root, {b.leaf(5), b.leaf(5)});
    b.tree.set_root(root);

    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{/*beta=*/1.0F, /*tau=*/0.5F, /*loss_baseline=*/0.0F};

    const core::TreeCut cut = core::select_tree_cut(b.tree, emb, q_unit, cal, 50);
    CHECK(is_valid_antichain(b.tree, cut), "cut must remain valid with loss_baseline==0",
          "loss_baseline zero");
    for (const core::SelectedNode &s : cut.nodes) {
        const float score = core::capability_score(*s.node, q_unit, cal);
        CHECK(std::isfinite(score),
              "capability_score must be finite when loss_baseline==0 (no inf/NaN)",
              "loss_baseline zero");
    }
}

// -----------------------------------------------------------------------------------
// (g) Fidelity/embedding dimension mismatch must fail fast (logic_error) — the single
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
    const core::Calibration cal{1.0F, 0.5F, 1.0F};

    bool threw = false;
    try {
        (void)core::select_tree_cut(b.tree, emb, q_unit, cal, 50);
    } catch (const std::logic_error &) {
        threw = true;
    }
    CHECK(threw, "fidelity dimension mismatch must throw std::logic_error", "dim mismatch");
}

// -----------------------------------------------------------------------------------
// (h) Empty tree: `select_tree_cut` must return an empty cut (no throw) rather than
//     dereferencing a nonexistent root (which would throw std::out_of_range). Mirrors the
//     `max_tokens == 0` empty-cut guard (Minor #2 + #4).
// -----------------------------------------------------------------------------------
void run_empty_tree() {
    const core::Tree tree;  // default-constructed: no nodes at all

    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{1.0F, 0.5F, 1.0F};

    bool threw = false;
    core::TreeCut cut;
    try {
        cut = core::select_tree_cut(tree, emb, q_unit, cal, 100);
    } catch (const std::out_of_range &) {
        threw = true;
    }
    CHECK(!threw, "empty tree must not throw std::out_of_range", "empty tree");
    CHECK(cut.nodes.empty(), "empty tree must yield an empty cut", "empty tree");
    CHECK(cut.token_count == 0, "empty-tree cut token_count must be 0", "empty tree");
}

// -----------------------------------------------------------------------------------
// (i) Degenerate last resort (Minor #3): even the root's own text exceeds `max_tokens`.
//     A not-capable root (text of 100 tokens) with 100-token leaves overflows every child
//     frame and escalates up to the root; the root's own 100 tokens still exceed the
//     50-token budget, so the cut MUST degenerate to the root as the sole representative.
//     That single forced node may legally push `token_count > max_tokens`, but it must
//     still form a valid every-leaf-represented antichain (ADR-0002 §2).
// -----------------------------------------------------------------------------------
void run_root_over_budget() {
    Builder b;
    const core::NodeId root = b.internal(100, 1.0F);  // root text alone = 100 tokens > 50
    b.link(root, {b.leaf(100), b.leaf(100)});         // huge leaves force escalation to root
    b.tree.set_root(root);

    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{1.0F, 0.5F, 1.0F};
    const std::size_t max_tokens = 50;

    const core::TreeCut cut = core::select_tree_cut(b.tree, emb, q_unit, cal, max_tokens);
    const std::vector<core::NodeId> ids = selected_ids(cut);
    CHECK(ids.size() == 1 && ids[0] == root,
          "root-over-budget must degenerate to the root as sole representative",
          "root over budget");
    CHECK(cut.token_count == estimate_tokens(b.tree.node(root).text),
          "degenerate cut token_count must equal the root's own tokens", "root over budget");
    CHECK(cut.token_count > max_tokens,
          "degenerate last resort may exceed max_tokens (single forced node)", "root over budget");
    CHECK(is_valid_antichain(b.tree, cut), "degenerate root cut must remain a valid antichain",
          "root over budget");
}

// -----------------------------------------------------------------------------------
// (j) Public query surface — retrieve() + assemble_context() end-to-end (ADR-0007 R3).
//     A, B, R (internal) with distinct texts; losses pick A as capable (0.2 < 0.5), B and
//     the root as not-capable (1.0 >= 0.5). All nodes cost 1 token (text <= 4 chars), so
//     with a generous budget the full-budget cut is {A, b1, b2} at 3 tokens: A halts its
//     branch as the capable representative; B descends into its leaves.
// -----------------------------------------------------------------------------------
void run_retrieve_end_to_end() {
    Builder b;
    const core::NodeId root = b.add("root!", /*leaf=*/false, 1.0F);
    const core::NodeId A = b.add("AAA", /*leaf=*/false, 0.2F);  // capable
    const core::NodeId B = b.add("BBB", /*leaf=*/false, 1.0F);  // not capable
    const core::NodeId a1 = b.add("a1", true, 0.0F);
    const core::NodeId a2 = b.add("a2", true, 0.0F);
    const core::NodeId b1 = b.add("b1", true, 0.0F);
    const core::NodeId b2 = b.add("b2", true, 0.0F);
    b.link(A, {a1, a2});
    b.link(B, {b1, b2});
    b.link(root, {A, B});
    b.tree.set_root(root);

    CountingEmbedder emb;
    const core::Calibration cal{/*beta=*/1.0F, /*tau=*/0.5F, /*loss_baseline=*/1.0F};

    const core::TreeCut cut =
        core::retrieve(b.tree, emb, cal, "the user's developer tooling?", 100);

    // normalize-once: `embed` must be called exactly once at the start of the query
    // (the traversal only queries `dim()` + stored fidelity/loss).
    CHECK(emb.embed_calls == 1, "retrieve must embed the prompt exactly once", "retrieve e2e");
    CHECK(is_valid_antichain(b.tree, cut), "retrieve cut must be a valid antichain",
          "retrieve e2e");
    const std::vector<core::NodeId> ids = selected_ids(cut);
    CHECK(ids.size() == 3 && contains(ids, A) && contains(ids, b1) && contains(ids, b2),
          "expected selected A (capable) + B's leaves (not capable)", "retrieve e2e");
    CHECK(cut.token_count == 3, "retrieve token_count must be the 3 selected 1-token nodes",
          "retrieve e2e");
    CHECK(cut.token_count <= 100, "retrieve cut must respect the budget", "retrieve e2e");

    const std::string ctx = core::assemble_context(cut, 100);
    const std::size_t pos_a = ctx.find("AAA");
    const std::size_t pos_b1 = ctx.find("b1");
    const std::size_t pos_b2 = ctx.find("b2");
    CHECK(pos_a != std::string::npos && pos_b1 != std::string::npos &&
              pos_b2 != std::string::npos && pos_a < pos_b1 && pos_b1 < pos_b2,
          "assembled context must contain the selected node texts in traversal order",
          "retrieve e2e");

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
// (k) Budget collapse through the public seam: max_tokens=2 forces B's frame to collapse
//     to {B} (its two 1-token leaves would be 2+1=3 > 2), yielding {A, B} at 2 tokens.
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

    const core::Calibration cal{1.0F, 0.5F, 1.0F};
    const core::TreeCut cut = core::retrieve(b.tree, CountingEmbedder{}, cal, "prompt", 2);

    CHECK(is_valid_antichain(b.tree, cut), "retrieve(budget=2) cut must remain a valid antichain",
          "retrieve budget");
    CHECK(cut.token_count <= 2, "retrieve(budget=2) must respect the budget", "retrieve budget");
    const std::vector<core::NodeId> ids = selected_ids(cut);
    CHECK(ids.size() == 2 && contains(ids, A) && contains(ids, B),
          "budget=2 must collapse B's frame to {A, B}", "retrieve budget");

    const std::string ctx = core::assemble_context(cut, 2);
    CHECK(ctx.find("AAA") != std::string::npos && ctx.find("BBB") != std::string::npos &&
              ctx.find("AAA") < ctx.find("BBB"),
          "collapsed context must contain A and B texts in order", "retrieve budget");
}

// -----------------------------------------------------------------------------------
// (l) retrieve() must fail fast on embedder-contract corruptions: a prompt embedding of
//     the wrong dimension, or an empty prompt embedding, both throw std::logic_error.
// -----------------------------------------------------------------------------------
void run_retrieve_dimension_mismatch_throws() {
    Builder b;
    const core::NodeId root = b.add("root!", false, 1.0F);
    b.link(root, {b.add("a1", true, 0.0F), b.add("a2", true, 0.0F)});
    b.tree.set_root(root);
    const core::Calibration cal{1.0F, 0.5F, 1.0F};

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
// (m) max_tokens == 0 through the public seam must yield the same empty cut as the direct
//     traversal (preserved locked behavior).
// -----------------------------------------------------------------------------------
void run_retrieve_zero_budget() {
    Builder b;
    const core::NodeId root = b.add("root!", false, 1.0F);
    b.link(root, {b.add("a1", true, 0.0F), b.add("a2", true, 0.0F)});
    b.tree.set_root(root);

    const core::Calibration cal{1.0F, 0.5F, 1.0F};
    const core::TreeCut cut = core::retrieve(b.tree, CountingEmbedder{}, cal, "prompt", 0);
    CHECK(cut.nodes.empty(), "retrieve(max_tokens=0) must yield an empty cut", "retrieve zero");
    CHECK(cut.token_count == 0, "retrieve(max_tokens=0) token_count must be 0", "retrieve zero");
}

// -----------------------------------------------------------------------------------
// (n) assemble_context's fail-fast budget guard: a MULTI-node cut whose token_count
//     exceeds the budget is corrupt (select_tree_cut never produces one) and must throw;
//     the documented degenerate last resort — exactly ONE forced representative over
//     budget — must still assemble.
// -----------------------------------------------------------------------------------
void run_assemble_context_budget_guard() {
    core::Node node_x;  // 1 token, valid address while the cut lives
    node_x.text = "X";
    core::Node node_y;
    node_y.text = "Y";

    {
        core::TreeCut corrupt;
        corrupt.nodes = {{0, &node_x, 0}, {1, &node_y, 1}};
        corrupt.token_count = 999;  // multi-node over-budget cut: corrupt
        bool threw = false;
        try {
            (void)core::assemble_context(corrupt, 5);
        } catch (const std::logic_error &) {
            threw = true;
        }
        CHECK(threw, "multi-node over-budget cut must be rejected with std::logic_error",
              "assemble guard");
    }
    {
        core::TreeCut degenerate;
        degenerate.nodes = {{0, &node_x, 0}};  // single forced representative
        degenerate.token_count = 999;          // the one documented over-budget exception
        bool threw = false;
        std::string ctx;
        try {
            ctx = core::assemble_context(degenerate, 5);
        } catch (const std::logic_error &) {
            threw = true;
        }
        CHECK(!threw, "degenerate single-representative over-budget cut must assemble",
              "assemble guard");
        CHECK(ctx.find('X') != std::string::npos, "degenerate cut must serialize its node text",
              "assemble guard");
    }
}

// -----------------------------------------------------------------------------------
// (o) compute_subtree_depths: the whole-tree post-order depth pass must fill every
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
// (p) compute_subtree_fidelity_loss: the subtree-scoped DP must reproduce the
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

}  // namespace

int main() {
    run_aggregate_overflow_repro();
    run_frame_collapse_to_x_continues_sibling();
    run_original_counterexample();
    run_budget_spread();
    run_zero_budget();
    run_exact_fit_allowed();
    run_loss_baseline_zero();
    run_dimension_mismatch_throws();
    run_empty_tree();
    run_root_over_budget();
    run_retrieve_end_to_end();
    run_retrieve_budget_respected();
    run_retrieve_dimension_mismatch_throws();
    run_retrieve_zero_budget();
    run_assemble_context_budget_guard();
    run_compute_subtree_depths();
    run_compute_subtree_fidelity_loss();

    if (g_failures == 0) {
        std::printf("setr-core-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-core-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
