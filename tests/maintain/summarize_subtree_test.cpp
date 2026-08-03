// summarize_subtree tests (slice 4c) — the offset-aware subtree summarization surface
// (ADR-0005 §3 (Fb″), ADR-0006 §2): C1 context assembly with the ε-gate + anchor walk,
// (E4) size enforcement with at most one re-prompt + deterministic hard truncation,
// S1 re-embed, S2-b canonical whole-tree DP recompute, and S3 fail-fast with no
// partial mutation.
//
// Zero-dependency assert harness (mirrors tests/core/main.cpp and
// tests/maintain/insert_leaf_test.cpp): CHECK macro + main returning failure. A
// FakeEmbedder (map overrides + deterministic hash-seeded fallback) supplies the
// re-embed coordinates; a scripted FakeLLM stands in for the Target LLM so the
// prompt shape, the call count (at most TWO calls), and the (E4) correction line are
// all observable. The tree fixtures are make_three_branch_tree-style: DP-consistent
// arenas built by hand, with fidelity norms either computed by the canonical
// `core::compute_fidelity_loss` or hand-set (never both on the same arena — the DP
// would overwrite hand-set values, and post-call the summarize's own DP overwrites
// them again).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
#include "tree_rag/core/tokens.hpp"
#include "tree_rag/core/tree.hpp"
#include "tree_rag/core/tree_node.hpp"
#include "tree_rag/maintain/summarize_subtree.hpp"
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

// The default calibration knobs (v0 defaults, ADR-0005 §3): every child qualifies,
// up to 3 anchors per child, α-gate 0.5.
const maintain::SummarizeOptions kDefaultOpts{.epsilon = 0.0F, .k_anchor = 3, .alpha = 0.5F};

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

// A scripted TargetLLM: call i returns script[i]; a call past the end of the script
// throws (a test that overshoots the intended call count fails loudly). Every request
// is copied so the tests can assert prompt shape and the (E4) correction line.
class FakeLLM : public maintain::TargetLLM {
   public:
    explicit FakeLLM(std::vector<std::string> script) : script_(std::move(script)) {}

    maintain::ChatResult complete(const maintain::ChatParams& params) const override {
        requests_.push_back(params);
        const std::size_t i = call_count_++;
        if (i >= script_.size()) {
            throw std::runtime_error("FakeLLM: unexpected call #" + std::to_string(i));
        }
        maintain::ChatResult result;
        result.content = script_[i];
        return result;
    }

    std::size_t call_count() const { return call_count_; }
    const std::vector<maintain::ChatParams>& requests() const { return requests_; }

   private:
    std::vector<std::string> script_;
    mutable std::size_t call_count_{0};
    mutable std::vector<maintain::ChatParams> requests_;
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
bool throws_logic_error(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::logic_error&) {
        return true;
    }
    return false;
}

bool throws_invalid_argument(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

// -----------------------------------------------------------------------------------
// Test fixtures
// -----------------------------------------------------------------------------------

// The canonical 8-node arena (mirrors insert_leaf's make_three_branch_tree, but with
// distinct, long-enough child texts so P = B's children sum to a budget M ≥ 5 and an
// in-budget draft is accepted on the FIRST call):
//   root(0, emb {0,0}) -> A(1, {-10,0}) -> a1(2,{-9,0}), a2(3,{-11,0})
//                         B(4, {10,0})  -> b1(5,{9,0}), b2(6,{11,0}), b3(7,{10,2})
core::Tree make_summarize_tree() {
    core::Tree t;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(root));

    core::Node a;
    a.text = "A";
    a.is_leaf = false;
    a.own_embedding = make_emb({-10.0F, 0.0F});
    t.add_node(std::move(a));
    core::Node a1;
    a1.text = "a1 fact about astronomy";
    a1.is_leaf = true;
    a1.own_embedding = make_emb({-9.0F, 0.0F});
    t.add_node(std::move(a1));
    core::Node a2;
    a2.text = "a2 fact about baking";
    a2.is_leaf = true;
    a2.own_embedding = make_emb({-11.0F, 0.0F});
    t.add_node(std::move(a2));

    core::Node b;
    b.text = "B";
    b.is_leaf = false;
    b.own_embedding = make_emb({10.0F, 0.0F});
    t.add_node(std::move(b));
    core::Node b1;
    b1.text = "b1 alpha fact about skiing";
    b1.is_leaf = true;
    b1.own_embedding = make_emb({9.0F, 0.0F});
    t.add_node(std::move(b1));
    core::Node b2;
    b2.text = "b2 beta fact about hiking";
    b2.is_leaf = true;
    b2.own_embedding = make_emb({11.0F, 0.0F});
    t.add_node(std::move(b2));
    core::Node b3;
    b3.text = "b3 gamma fact about sailing";
    b3.is_leaf = true;
    b3.own_embedding = make_emb({10.0F, 2.0F});
    t.add_node(std::move(b3));

    t.node(0).child_ids = {1, 4};
    t.node(1).child_ids = {2, 3};
    t.node(4).child_ids = {5, 6, 7};

    t.set_root(0);
    return t;
}

// P(0) with two internal children C1(1) and C2(3), each holding one leaf (L1=2, L2=4).
// Fidelity is HAND-SET by the tests (never compute_fidelity_loss here — it would
// overwrite); the arena stays DP-valid (every internal has children, every
// own_embedding set) so the summarize's final whole-tree recompute succeeds.
core::Tree make_epsilon_tree() {
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(p));

    core::Node c1;
    c1.text = "cluster one fact";
    c1.is_leaf = false;
    c1.own_embedding = make_emb({0.5F, 0.0F});
    t.add_node(std::move(c1));
    core::Node l1;
    l1.text = "L1 fact";
    l1.is_leaf = true;
    l1.own_embedding = make_emb({0.5F, 0.0F});
    t.add_node(std::move(l1));

    core::Node c2;
    c2.text = "cluster two fact";
    c2.is_leaf = false;
    c2.own_embedding = make_emb({-0.5F, 0.0F});
    t.add_node(std::move(c2));
    core::Node l2;
    l2.text = "L2 fact";
    l2.is_leaf = true;
    l2.own_embedding = make_emb({-0.5F, 0.0F});
    t.add_node(std::move(l2));

    t.node(0).child_ids = {1, 3};
    t.node(1).child_ids = {2};
    t.node(3).child_ids = {4};

    t.set_root(0);
    return t;
}

// P(0) -> C(1) with one internal X1(2, low drift), one internal X2(3, high drift) and
// two leaves L1(4), L2(5); X1 holds L5(6), X2 holds L6(7). Fidelity is HAND-SET by the
// test: C's drift {1,0} sets the α-gate at 0.5, X1 {0.1,0} is α-eligible, X2 {0.8,0}
// is α-ineligible despite owning the STRONGEST corrected-position score.
core::Tree make_anchor_tree() {
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(p));

    core::Node c;
    c.text = "C summary";
    c.is_leaf = false;
    c.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(c));

    core::Node x1;
    x1.text = "X1 summary";
    x1.is_leaf = false;
    x1.own_embedding = make_emb({1.5F, 0.3F});
    t.add_node(std::move(x1));
    core::Node x2;
    x2.text = "X2 summary";
    x2.is_leaf = false;
    x2.own_embedding = make_emb({0.5F, 0.0F});
    t.add_node(std::move(x2));
    core::Node l1;
    l1.text = "L1 fact";
    l1.is_leaf = true;
    l1.own_embedding = make_emb({2.0F, 0.0F});
    t.add_node(std::move(l1));
    core::Node l2;
    l2.text = "L2 fact";
    l2.is_leaf = true;
    l2.own_embedding = make_emb({3.0F, 0.0F});
    t.add_node(std::move(l2));

    core::Node l5;
    l5.text = "L5 fact";
    l5.is_leaf = true;
    l5.own_embedding = make_emb({1.5F, 0.3F});
    t.add_node(std::move(l5));
    core::Node l6;
    l6.text = "L6 fact";
    l6.is_leaf = true;
    l6.own_embedding = make_emb({0.5F, 2.0F});
    t.add_node(std::move(l6));

    t.node(0).child_ids = {1};
    t.node(1).child_ids = {2, 3, 4, 5};
    t.node(2).child_ids = {6};
    t.node(3).child_ids = {7};

    t.set_root(0);
    return t;
}

// P(0) with two leaf children "ab"(1) and "cd"(2): each estimates to 1 token, so the
// children budget is M = 2 — a tight (E4) size-enforcement arena.
core::Tree make_size_tree() {
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(p));

    core::Node c1;
    c1.text = "ab";
    c1.is_leaf = true;
    c1.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(c1));
    core::Node c2;
    c2.text = "cd";
    c2.is_leaf = true;
    c2.own_embedding = make_emb({2.0F, 0.0F});
    t.add_node(std::move(c2));

    t.node(0).child_ids = {1, 2};

    t.set_root(0);
    return t;
}

// -----------------------------------------------------------------------------------
// (1) Basic rewrite + re-embed + DP (C1/S1/S2-b): an in-budget draft is accepted on
// the first call, P's text/own_embedding are updated, the prompt carries the labeled
// child summaries + budget line (and never dumps full subtrees), and the post-call
// fidelity/loss equal the canonical whole-tree DP.
// -----------------------------------------------------------------------------------
void run_basic_rewrite_reembed_dp() {
    core::Tree tree = make_summarize_tree();
    core::compute_fidelity_loss(tree, 2);  // canonical state (as in production)
    FakeEmbedder emb(2);
    emb.overrides["coherent parent summary"] = {3.5F, -1.5F};
    FakeLLM llm({"coherent parent summary"});

    const maintain::SummarizeResult res = maintain::summarize_subtree(
        tree, emb, llm, kDefaultOpts, 4);

    const std::size_t m = core::estimate_tokens(tree.node(5).text) +
                          core::estimate_tokens(tree.node(6).text) +
                          core::estimate_tokens(tree.node(7).text);

    CHECK(tree.node(4).text == "coherent parent summary",
          "P's summary must be the LLM draft", "basic");
    CHECK(emb_approx(tree.node(4).own_embedding, make_emb({3.5F, -1.5F})),
          "P's own_embedding must be the S1 re-embed of the final summary", "basic");
    CHECK(llm.call_count() == 1, "an in-budget draft must need exactly one call", "basic");
    CHECK(!res.truncated, "an in-budget draft must not be truncated", "basic");

    // Request shape: one system + one user message, temperature 0, transport bound 2M+64.
    CHECK(llm.requests().size() == 1, "exactly one recorded request", "basic");
    const maintain::ChatParams& req = llm.requests()[0];
    CHECK(req.messages.size() == 2 && req.messages[0].role == "system" &&
              req.messages[1].role == "user",
          "the request must carry one system + one user message", "basic");
    CHECK(req.temperature == 0.0F,
          "the summarization call must be temperature 0 (deterministic rewrite)", "basic");
    CHECK(req.max_tokens == m * 2 + 64,
          "max_tokens must be the transport bound 2M + 64, far above the real limit", "basic");

    // C1 prompt shape: labeled child summaries, the budget line with the real M, and
    // the system prompt's rule-5 token cap.
    const std::string& user = req.messages[1].content;
    CHECK(contains(user, "Child 1: " + tree.node(5).text) &&
              contains(user, "Child 2: " + tree.node(6).text) &&
              contains(user, "Child 3: " + tree.node(7).text),
          "each child's summary must appear on its labeled line", "basic");
    const std::string budget_line =
        "Budget: children total \u2248 " + std::to_string(m) +
        " tokens; your summary must be \u2264 " + std::to_string(m) + " tokens.";
    CHECK(contains(user, budget_line),
          "the user message must carry the C1 budget line with the exact M", "basic");
    CHECK(contains(user, "\u2264 " + std::to_string(m) + " tokens."),
          "the budget cap must be stated in the user message", "basic");
    CHECK(contains(req.messages[0].content, "no more than " + std::to_string(m) + " tokens."),
          "the system prompt must carry rule 5's concrete budget", "basic");

    // Leaf texts appear ONLY as anchors: the leaf children have no descendants, so no
    // anchor block exists, and the sibling A-subtree's leaf texts are never dumped.
    CHECK(!contains(user, "Anchors for child"),
          "leaf children have no descendants: no anchor blocks", "basic");
    CHECK(!contains(user, tree.node(2).text) && !contains(user, tree.node(3).text),
          "sibling-subtree leaf texts must never be dumped into the prompt", "basic");

    // S2-b: the post-call fidelity/loss must equal an independent canonical DP over
    // the same final state (mirrors insert_leaf's DP-matches-canonical pattern).
    core::Tree recomputed = make_summarize_tree();
    recomputed.node(4).text = "coherent parent summary";
    recomputed.node(4).own_embedding = make_emb({3.5F, -1.5F});
    core::compute_fidelity_loss(recomputed, 2);

    CHECK(node_count(recomputed) == node_count(tree),
          "independent recompute must match the arena size", "basic-dp");
    const std::size_t n = node_count(tree);
    for (std::size_t i = 0; i < n; ++i) {
        const core::Node& a = tree.node(static_cast<core::NodeId>(i));
        const core::Node& b = recomputed.node(static_cast<core::NodeId>(i));
        CHECK(floats_approx(a.fidelity, b.fidelity),
              "summarize's stored fidelity must equal the canonical DP", "basic-dp");
        CHECK(std::fabs(a.loss - b.loss) <= kTol,
              "summarize's stored loss must equal the canonical DP", "basic-dp");
    }
}

// -----------------------------------------------------------------------------------
// (2) ε gate: a child whose ||fidelity|| ≥ ε contributes anchors; a child below ε
// contributes no anchor block at all.
// -----------------------------------------------------------------------------------
void run_epsilon_gate() {
    core::Tree tree = make_epsilon_tree();
    // Hand-set fidelity — NO compute_fidelity_loss before the call (it would
    // overwrite); the post-call DP is free to overwrite, no fidelity assertions after.
    tree.node(1).fidelity = {0.5F, 0.0F};  // C1: ||fidelity|| = 0.5 ≥ ε = 0.4 -> anchors
    tree.node(3).fidelity = {0.1F, 0.0F};  // C2: ||fidelity|| = 0.1 < ε = 0.4 -> no walk
    tree.node(2).fidelity = {0.0F, 0.0F};
    tree.node(4).fidelity = {0.0F, 0.0F};
    tree.node(0).fidelity = {0.0F, 0.0F};
    FakeEmbedder emb(2);
    FakeLLM llm({"accepted"});

    const maintain::SummarizeResult res = maintain::summarize_subtree(
        tree, emb, llm,
        maintain::SummarizeOptions{.epsilon = 0.4F, .k_anchor = 3, .alpha = 0.5F}, 0);

    CHECK(llm.call_count() == 1 && !res.truncated,
          "one in-budget call, no truncation", "epsilon");

    const std::string& user = llm.requests()[0].messages[1].content;
    CHECK(contains(user, "Child 1: " + tree.node(1).text) &&
              contains(user, "Child 2: " + tree.node(3).text),
          "both children must appear on their labeled lines", "epsilon");
    CHECK(contains(user, "Anchors for child 1: " + tree.node(2).text),
          "the qualifying child must contribute its leaf as an anchor", "epsilon");
    CHECK(!contains(user, "Anchors for child 2"),
          "the sub-epsilon child must contribute no anchor block", "epsilon");
}

// -----------------------------------------------------------------------------------
// (3) Anchor walk + α-gate: internal candidates are gated strictly by
// ||fidelity(X)|| < alpha·||fidelity(C)||; leaves always pass; the top-k are emitted
// by corrected-position score with ties broken by lower arena id. X2 owns the
// STRONGEST score in the subtree — without the α-gate the top-3 would be {X2, L1, L2}
// — so its exclusion proves the gate, not the top-k.
// -----------------------------------------------------------------------------------
void run_anchor_walk_alpha_gate() {
    core::Tree tree = make_anchor_tree();
    // Hand-set fidelity — NO compute_fidelity_loss before the call.
    tree.node(1).fidelity = {1.0F, 0.0F};  // C:  ||fidelity|| = 1.0, α-gate = 0.5
    tree.node(2).fidelity = {0.1F, 0.0F};  // X1: α-eligible (0.1 < 0.5)
    tree.node(3).fidelity = {0.8F, 0.0F};  // X2: α-INELIGIBLE (0.8 ≥ 0.5)
    tree.node(0).fidelity = {0.0F, 0.0F};
    for (const core::NodeId leaf : {core::NodeId(4), core::NodeId(5), core::NodeId(6),
                                    core::NodeId(7)}) {
        tree.node(leaf).fidelity = {0.0F, 0.0F};
    }

    // Gate eligibility, computed from the hand-set state.
    CHECK(norm2(tree.node(2).fidelity) < 0.5F * norm2(tree.node(1).fidelity),
          "X1's drift must be strictly below the α-gate", "alpha");
    CHECK(norm2(tree.node(3).fidelity) >= 0.5F * norm2(tree.node(1).fidelity),
          "X2's drift must sit at or above the α-gate", "alpha");

    // X2's corrected position {1.3, 0} would score cos = 1.0 — above X1's ~0.983.
    const core::Embedding c_fid = make_emb({1.0F, 0.0F});
    CHECK(core::cosine_similarity(make_emb({1.3F, 0.0F}), c_fid) >
              core::cosine_similarity(make_emb({1.6F, 0.3F}), c_fid),
          "X2 would be the top-scoring anchor if it were eligible", "alpha");

    FakeEmbedder emb(2);
    FakeLLM llm({"ok draft"});

    const maintain::SummarizeResult res = maintain::summarize_subtree(
        tree, emb, llm, kDefaultOpts, 0);

    CHECK(llm.call_count() == 1 && !res.truncated,
          "one in-budget call, no truncation", "alpha");

    const std::string& user = llm.requests()[0].messages[1].content;
    CHECK(contains(user, "Child 1: " + tree.node(1).text),
          "C's summary must be the single child line", "alpha");
    const std::string expected_anchors = "Anchors for child 1: " + tree.node(4).text +
                                         "; " + tree.node(5).text + "; " +
                                         tree.node(2).text;
    CHECK(contains(user, expected_anchors),
          "top-3 must be L1, L2 (tie -> lower arena id) then X1; X2 gated out", "alpha");
    CHECK(!contains(user, tree.node(3).text),
          "the α-ineligible X2 must never be an anchor", "alpha");
    CHECK(!contains(user, tree.node(6).text) && !contains(user, tree.node(7).text),
          "below-top-k candidates must not appear in the prompt", "alpha");
}

// -----------------------------------------------------------------------------------
// (4) Size enforcement (E4): an in-budget draft is accepted with ONE call; an
// oversized draft triggers exactly ONE re-prompt carrying the correction line; when
// both drafts exceed M the summary is hard-truncated (truncated = true) and never
// causes a third call.
// -----------------------------------------------------------------------------------
void run_size_enforcement() {
    // (a) Compliant first draft: one call, no truncation.
    {
        core::Tree tree = make_size_tree();
        core::compute_fidelity_loss(tree, 2);
        FakeEmbedder emb(2);
        FakeLLM llm({"short ok"});

        const maintain::SummarizeResult res = maintain::summarize_subtree(
            tree, emb, llm, kDefaultOpts, 0);

        CHECK(llm.call_count() == 1,
              "an in-budget draft must be accepted on the first call", "size-a");
        CHECK(!res.truncated, "an in-budget draft must not be truncated", "size-a");
        CHECK(tree.node(0).text == "short ok",
              "P's text must be the accepted first draft", "size-a");
    }

    // (b) Oversized first draft: exactly one re-prompt with the correction line.
    {
        core::Tree tree = make_size_tree();
        core::compute_fidelity_loss(tree, 2);
        FakeEmbedder emb(2);
        const std::string first =
            "this is a very long draft that definitely exceeds the token budget by a large margin";
        const std::string second = "tight now";
        FakeLLM llm({first, second});

        const maintain::SummarizeResult res = maintain::summarize_subtree(
            tree, emb, llm, kDefaultOpts, 0);

        CHECK(llm.call_count() == 2,
              "an oversized draft must trigger exactly one re-prompt", "size-b");
        CHECK(!res.truncated, "the corrected draft fits: no hard truncation", "size-b");
        CHECK(tree.node(0).text == "tight now",
              "P's text must be the corrected second draft", "size-b");

        const std::size_t m = core::estimate_tokens(tree.node(1).text) +
                              core::estimate_tokens(tree.node(2).text);
        const std::string correction =
            "Your previous response was " + std::to_string(core::estimate_tokens(first)) +
            " tokens; the limit is " + std::to_string(m) +
            ". Rewrite the summary so it is at most " + std::to_string(m) +
            " tokens, keeping the same coverage.";
        CHECK(llm.requests().size() == 2, "two recorded requests", "size-b");
        CHECK(contains(llm.requests()[1].messages[1].content, correction),
              "the re-prompt must carry the E4 correction line naming the previous "
              "token count",
              "size-b");
        CHECK(contains(llm.requests()[1].messages[1].content, "previous response was"),
              "the correction line must mention the previous response", "size-b");
        CHECK(contains(llm.requests()[1].messages[1].content, "Child 1: " + tree.node(1).text),
              "the re-prompt must keep the same child content", "size-b");
    }

    // (c) Both drafts oversized: hard truncation, truncated = true, never a third call.
    {
        core::Tree tree = make_size_tree();
        core::compute_fidelity_loss(tree, 2);
        FakeEmbedder emb(2);
        FakeLLM llm({"way too long first draft with lots of words exceeding the budget "
                     "entirely",
                     "still far too long and exceeding the limit again"});

        const maintain::SummarizeResult res = maintain::summarize_subtree(
            tree, emb, llm, kDefaultOpts, 0);

        CHECK(llm.call_count() == 2,
              "the (E4) fallback must never make a third call", "size-c");
        CHECK(res.truncated, "two oversized drafts must hard-truncate", "size-c");
        const std::size_t m = core::estimate_tokens(tree.node(1).text) +
                              core::estimate_tokens(tree.node(2).text);
        CHECK(core::estimate_tokens(tree.node(0).text) <= m,
              "the truncated summary must fit the budget M", "size-c");
        CHECK(tree.node(0).text == "still far",
              "truncation must cut at the last boundary before 4M+3 (deterministic)",
              "size-c");
    }
}

// -----------------------------------------------------------------------------------
// (5) Fail fast (S3): every contract violation throws before any LLM call (except the
// embed-dimension mismatch, which fires AFTER the call but BEFORE any mutation), and
// the tree is left unmutated in every case.
// -----------------------------------------------------------------------------------
void run_fail_fast() {
    // P is a leaf -> std::logic_error.
    {
        core::Tree tree = make_summarize_tree();
        core::compute_fidelity_loss(tree, 2);
        FakeEmbedder emb(2);
        FakeLLM llm({"whatever"});
        const std::string before = tree.node(5).text;
        const bool threw = throws_logic_error([&] {
            (void)maintain::summarize_subtree(tree, emb, llm, kDefaultOpts, 5);
        });
        CHECK(threw, "P being a leaf must throw std::logic_error", "fail-leaf");
        CHECK(llm.call_count() == 0,
              "the leaf-P guard must fire before any LLM call", "fail-leaf");
        CHECK(tree.node(5).text == before,
              "a rejected summarize must not mutate the tree", "fail-leaf");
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
        FakeLLM llm({"whatever"});
        const std::string before = tree.node(0).text;
        const bool threw = throws_logic_error([&] {
            (void)maintain::summarize_subtree(tree, emb, llm, kDefaultOpts, 0);
        });
        CHECK(threw, "a childless internal P must throw std::logic_error", "fail-childless");
        CHECK(llm.call_count() == 0,
              "the childless-P guard must fire before any LLM call", "fail-childless");
        CHECK(tree.node(0).text == before,
              "a rejected summarize must not mutate the tree", "fail-childless");
    }

    // k_anchor == 0 -> std::invalid_argument.
    {
        core::Tree tree = make_summarize_tree();
        core::compute_fidelity_loss(tree, 2);
        FakeEmbedder emb(2);
        FakeLLM llm({"whatever"});
        const bool threw = throws_invalid_argument([&] {
            (void)maintain::summarize_subtree(
                tree, emb, llm,
                maintain::SummarizeOptions{.epsilon = 0.0F, .k_anchor = 0, .alpha = 0.5F}, 4);
        });
        CHECK(threw, "k_anchor == 0 must throw std::invalid_argument", "fail-k");
        CHECK(llm.call_count() == 0,
              "the k_anchor guard must fire before any LLM call", "fail-k");
    }

    // alpha == 0 and alpha == 1 -> std::invalid_argument.
    {
        core::Tree tree = make_summarize_tree();
        core::compute_fidelity_loss(tree, 2);
        FakeEmbedder emb(2);
        FakeLLM llm({"whatever"});
        const bool threw_zero = throws_invalid_argument([&] {
            (void)maintain::summarize_subtree(
                tree, emb, llm,
                maintain::SummarizeOptions{.epsilon = 0.0F, .k_anchor = 3, .alpha = 0.0F}, 4);
        });
        const bool threw_one = throws_invalid_argument([&] {
            (void)maintain::summarize_subtree(
                tree, emb, llm,
                maintain::SummarizeOptions{.epsilon = 0.0F, .k_anchor = 3, .alpha = 1.0F}, 4);
        });
        CHECK(threw_zero && threw_one,
              "alpha outside (0, 1) must throw std::invalid_argument", "fail-alpha");
        CHECK(llm.call_count() == 0,
              "the alpha guard must fire before any LLM call", "fail-alpha");
    }

    // epsilon < 0 -> std::invalid_argument.
    {
        core::Tree tree = make_summarize_tree();
        core::compute_fidelity_loss(tree, 2);
        FakeEmbedder emb(2);
        FakeLLM llm({"whatever"});
        const bool threw = throws_invalid_argument([&] {
            (void)maintain::summarize_subtree(
                tree, emb, llm,
                maintain::SummarizeOptions{.epsilon = -1.0F, .k_anchor = 3, .alpha = 0.5F}, 4);
        });
        CHECK(threw, "epsilon < 0 must throw std::invalid_argument", "fail-eps");
        CHECK(llm.call_count() == 0,
              "the epsilon guard must fire before any LLM call", "fail-eps");
    }

    // A child of P with an unset (empty) own_embedding -> std::logic_error.
    {
        core::Tree tree = make_summarize_tree();
        core::compute_fidelity_loss(tree, 2);
        tree.node(5).own_embedding = core::Embedding{};  // corrupt b1's embedding
        FakeEmbedder emb(2);
        FakeLLM llm({"whatever"});
        const std::string before = tree.node(4).text;
        const bool threw = throws_logic_error([&] {
            (void)maintain::summarize_subtree(tree, emb, llm, kDefaultOpts, 4);
        });
        CHECK(threw, "a child with unset own_embedding must throw std::logic_error",
              "fail-child-emb");
        CHECK(llm.call_count() == 0,
              "the child-embedding boundary pass must run before any LLM call",
              "fail-child-emb");
        CHECK(tree.node(4).text == before,
              "a rejected summarize must not mutate the tree", "fail-child-emb");
    }

    // Embedder returns a wrong-size vector for the final draft -> std::logic_error
    // AFTER the LLM call but BEFORE any mutation (mutation is post-success).
    {
        core::Tree tree = make_summarize_tree();
        core::compute_fidelity_loss(tree, 2);
        FakeEmbedder emb(2);
        emb.overrides["draft text"] = {1.0F, 0.0F, 9.0F};  // size 3 != dim() 2
        FakeLLM llm({"draft text"});
        const std::string before_text = tree.node(4).text;
        const core::Embedding before_emb = tree.node(4).own_embedding;
        const bool threw = throws_logic_error([&] {
            (void)maintain::summarize_subtree(tree, emb, llm, kDefaultOpts, 4);
        });
        CHECK(threw, "a wrong-size re-embed must throw std::logic_error", "fail-dim");
        CHECK(llm.call_count() == 1,
              "the re-embed happens after the successful draft: one LLM call occurred",
              "fail-dim");
        CHECK(tree.node(4).text == before_text,
              "the tree must stay unmutated on a re-embed failure", "fail-dim");
        CHECK(emb_approx(tree.node(4).own_embedding, before_emb),
              "P's own_embedding must stay unmutated on a re-embed failure", "fail-dim");
    }
}

// -----------------------------------------------------------------------------------
// (6) Truncation determinism: the same inputs (same arena, same script) produce the
// same final text and the same truncated flag on every run.
// -----------------------------------------------------------------------------------
struct OverflowOutcome {
    std::string text;
    bool truncated;
};

OverflowOutcome run_size_overflow_scenario() {
    core::Tree tree = make_size_tree();
    core::compute_fidelity_loss(tree, 2);
    FakeEmbedder emb(2);
    FakeLLM llm({"way too long first draft with lots of words exceeding the budget "
                 "entirely",
                 "still far too long and exceeding the limit again"});
    const maintain::SummarizeResult res = maintain::summarize_subtree(
        tree, emb, llm, kDefaultOpts, 0);
    return {tree.node(0).text, res.truncated};
}

void run_truncation_determinism() {
    const OverflowOutcome first = run_size_overflow_scenario();
    const OverflowOutcome second = run_size_overflow_scenario();
    CHECK(first.truncated, "the scenario must be a truncation scenario", "determinism");
    CHECK(first.text == second.text,
          "two identical runs must produce the same final summary", "determinism");
    CHECK(first.truncated == second.truncated,
          "two identical runs must agree on the truncated flag", "determinism");
}

}  // namespace

int main() {
    run_basic_rewrite_reembed_dp();
    run_epsilon_gate();
    run_anchor_walk_alpha_gate();
    run_size_enforcement();
    run_fail_fast();
    run_truncation_determinism();

    if (g_failures == 0) {
        std::printf("tree-rag-maintain-summarize-subtree-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "tree-rag-maintain-summarize-subtree-test: %d CHECK(S) FAILED\n",
                 g_failures);
    return EXIT_FAILURE;
}
