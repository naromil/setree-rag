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

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "tree_rag/core/capability.hpp"
#include "tree_rag/core/embedder.hpp"
#include "tree_rag/core/embedding.hpp"
#include "tree_rag/core/tree.hpp"
#include "tree_rag/core/tree_cut.hpp"
#include "tree_rag/core/tree_node.hpp"

namespace core = tree_rag::core;

namespace {

// Failure counter + CHECK macro (assert-like, non-aborting, prints + counts).
int g_failures = 0;
#define CHECK(cond, msg, tag)                                                           \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            ++g_failures;                                                               \
            std::fprintf(stderr, "  FAIL: %s | %s\n", (msg), (tag));                    \
        }                                                                               \
    } while (0)

constexpr std::size_t kDim = 4;                    // ambient embedder dim (matches layout)
constexpr std::size_t kBudgets[] = {1, 2, 3, 5, 10, 20, 50, 100, 200, 1000};

// A minimal fixed-dim embedder. On the query path `select_tree_cut` only queries
// `dim()` (the per-node embed was removed — Major #3); `embed` is provided for
// interface completeness and returns a zero vector of the ambient dimension.
struct TestEmbedder : core::Embedder {
    std::size_t dim() const override { return kDim; }
    std::vector<float> embed(std::string_view) const override {
        return std::vector<float>(kDim, 0.0F);
    }
};

// Convenience token estimator mirroring the implementation (used to double-check
// `cut.token_count`, so it is deliberately re-derived here, not shared).
std::size_t estimate_tokens(const std::string& text) {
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
    core::NodeId leaf(std::size_t tokens) { return add(std::string(4 * tokens, 'l'), /*leaf=*/true, 0.0F); }
};

// Every root-to-leaf path must contain exactly one selected node (ADR-0002 §2), and
// `token_count` must equal the sum of the selected nodes' token costs.
bool is_valid_antichain(const core::Tree& tree, const core::TreeCut& cut) {
    if (cut.nodes.empty()) {
        return false;
    }
    std::unordered_set<core::NodeId> selected;
    std::size_t sum = 0;
    for (const core::SelectedNode& s : cut.nodes) {
        selected.insert(s.id);
        sum += estimate_tokens(s.node->text);
    }
    if (sum != cut.token_count) {
        return false;
    }
    std::function<bool(core::NodeId, std::size_t)> check =
        [&](core::NodeId id, std::size_t count) -> bool {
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

std::vector<core::NodeId> selected_ids(const core::TreeCut& cut) {
    std::vector<core::NodeId> ids;
    ids.reserve(cut.nodes.size());
    for (const core::SelectedNode& s : cut.nodes) {
        ids.push_back(s.id);
    }
    return ids;
}

bool contains(const std::vector<core::NodeId>& ids, core::NodeId id) {
    for (core::NodeId i : ids) {
        if (i == id) {
            return true;
        }
    }
    return false;
}

void assert_valid_within_budget(const core::Tree& tree, const core::TreeCut& cut,
                                std::size_t max_tokens, const char* tag) {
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
    const core::NodeId r1 = b.leaf(10), r2 = b.leaf(10);
    const core::NodeId s1 = b.leaf(10), s2 = b.leaf(10);
    const core::NodeId y1 = b.leaf(10), y2 = b.leaf(10);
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
    const core::NodeId a1 = b.leaf(10), a2 = b.leaf(10);
    const core::NodeId b1 = b.leaf(10), b2 = b.leaf(10);
    const core::NodeId y1 = b.leaf(10), y2 = b.leaf(10);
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
    CHECK(cut.token_count == 10, "X-frame collapse must produce {X,Y} at 10 tokens", "frame collapse to X");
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
    const core::NodeId a1 = b.leaf(10), a2 = b.leaf(10);
    const core::NodeId b1 = b.leaf(40), b2 = b.leaf(10);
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
    CHECK(cut.token_count == 10 + 10 + 5, "token_count = a1+a2+B = 25", "original counterexample {a1,a2,B}");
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
        CHECK(contains(selected_ids(cut), leaf10), "exact-fit leaf must be selected", "exact fit leaf");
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
    for (const core::SelectedNode& s : cut.nodes) {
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
    } catch (const std::logic_error&) {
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
    } catch (const std::out_of_range&) {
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
    b.link(root, {b.leaf(100), b.leaf(100)});          // huge leaves force escalation to root
    b.tree.set_root(root);

    TestEmbedder emb;
    const core::Embedding q_unit{std::vector<float>(kDim, 0.0F)};
    const core::Calibration cal{1.0F, 0.5F, 1.0F};
    const std::size_t max_tokens = 50;

    const core::TreeCut cut = core::select_tree_cut(b.tree, emb, q_unit, cal, max_tokens);
    const std::vector<core::NodeId> ids = selected_ids(cut);
    CHECK(ids.size() == 1 && ids[0] == root,
          "root-over-budget must degenerate to the root as sole representative", "root over budget");
    CHECK(cut.token_count == estimate_tokens(b.tree.node(root).text),
          "degenerate cut token_count must equal the root's own tokens", "root over budget");
    CHECK(cut.token_count > max_tokens,
          "degenerate last resort may exceed max_tokens (single forced node)", "root over budget");
    CHECK(is_valid_antichain(b.tree, cut),
          "degenerate root cut must remain a valid antichain", "root over budget");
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

    if (g_failures == 0) {
        std::printf("tree-rag-core-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "tree-rag-core-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
