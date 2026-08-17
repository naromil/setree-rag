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

#include <atomic>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "setr/core/embedder.hpp"
#include "setr/core/embedding.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/tokens.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/maintain/summarize_draft.hpp"
#include "setr/maintain/summarize_subtree.hpp"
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

// The default calibration knobs (v0 defaults, ADR-0005 §3): every child qualifies,
// up to 3 anchors per child, α-gate 0.5.
const maintain::SummarizeOptions kDefaultOpts{.epsilon = 0.0F, .k_anchor = 3, .alpha = 0.5F};

// The soft output budget used by the (C1-cap) tests: far below the cap fixture's
// raw Σ (~78 tokens) so the cap engages. Under the SOFT semantics the child count
// is irrelevant — children are sent full whatever the cap.
constexpr std::size_t kCapTokens = 20;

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
        embedded_texts.push_back(key);  // recorded so tests can assert WHAT was embedded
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

    // Every text embed() has been asked for, in call order (the maintenance path
    // embeds exactly the final draft, so a one-element history is the norm).
    // Single-threaded-only: no lock guards this vector (unlike FakeLLM's
    // requests_).
    mutable std::vector<std::string> embedded_texts;

  private:
    std::size_t dim_;
};

// A scripted TargetLLM: call i returns script[i]; a call past the end of the script
// throws (a test that overshoots the intended call count fails loudly). Every request
// is copied so the tests can assert prompt shape and the (E4) correction line.
// `context_window` defaults to SIZE_MAX (no input truncation) so existing tests are
// byte-identical; a truncation test passes a small window.
class FakeLLM : public maintain::TargetLLM {
  public:
    explicit FakeLLM(std::vector<maintain::ChatResult> script,
                     std::size_t context_window = std::numeric_limits<std::size_t>::max())
        : script_(std::move(script)), context_window_(context_window) {}

    maintain::ChatResult complete(const maintain::ChatParams &params) const override {
        std::lock_guard<std::mutex> lock(requests_mutex_);
        requests_.push_back(params);
        const std::size_t i = call_count_++;
        if (i >= script_.size()) {
            throw std::runtime_error("FakeLLM: unexpected call #" + std::to_string(i));
        }
        return script_[i];
    }

    std::size_t context_window() const override { return context_window_; }

    std::size_t call_count() const { return call_count_.load(); }
    // Copies of every request, in call order, taken under the same lock that
    // guards complete()'s push (by value: a copy is the safe surface).
    std::vector<maintain::ChatParams> requests() const {
        std::lock_guard<std::mutex> lock(requests_mutex_);
        return requests_;
    }

  private:
    std::vector<maintain::ChatResult> script_;
    std::size_t context_window_;
    mutable std::atomic<std::size_t> call_count_{0};
    mutable std::vector<maintain::ChatParams> requests_;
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

bool emb_approx(const core::Embedding &a, const core::Embedding &b) {
    return floats_approx(a.values, b.values);
}

std::size_t node_count(const core::Tree &t) {
    std::size_t n = 0;
    while (true) {
        try {
            (void)t.node(static_cast<core::NodeId>(n));
            ++n;
        } catch (const std::out_of_range &) {
            break;
        }
    }
    return n;
}

bool contains(const std::string &haystack, std::string_view needle) {
    return haystack.find(needle) != std::string::npos;
}

// Extracts the "children total ≈ N tokens" value from a user content string —
// the budget line's context clause, which reports M_sent (the SENT children
// total) under input truncation (ADR-0017 §8). Returns 0 when absent.
std::size_t parse_children_total(const std::string &user) {
    const std::string marker = "children total \u2248 ";
    const std::size_t pos = user.find(marker);
    if (pos == std::string::npos) {
        return 0;
    }
    const std::size_t start = pos + marker.size();
    std::size_t end = start;
    while (end < user.size() && std::isdigit(static_cast<unsigned char>(user[end]))) {
        ++end;
    }
    return static_cast<std::size_t>(std::stoull(user.substr(start, end - start)));
}

float norm2(const std::vector<float> &v) {
    float acc = 0.0F;
    for (const float x : v) {
        acc += x * x;
    }
    return std::sqrt(acc);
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

bool throws_invalid_argument(const std::function<void()> &fn) {
    try {
        fn();
    } catch (const std::invalid_argument &) {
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

// root(0) -> P(1) with two leaf children L1(2), L2(3): the Subtree-scope seam
// arena. P is INTERNAL (not the root), so a Subtree commit has an ancestor whose
// fidelity/loss must stay untouched; P's children are leaves, so the draft phase
// needs no anchor walks.
core::Tree make_commit_subtree_tree() {
    core::Tree t;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(root));

    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(p));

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

    t.node(0).child_ids = {1};
    t.node(1).child_ids = {2, 3};

    t.set_root(0);
    return t;
}

// P(0) with three leaf children whose texts are long (c1 = 110c → 27, c2 = 103c → 25,
// c3 = 110c → 27, so the raw budget M = 79): the soft-output-budget arena — a cap of
// kCapTokens must engage, and every child must appear FULL in the prompt regardless.
core::Tree make_cap_tree() {
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(p));

    core::Node c1;
    c1.text = "alpha fact one alpha fact two alpha fact three alpha fact four "
              "alpha fact five alpha fact six alpha fact seven";
    c1.is_leaf = true;
    c1.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(c1));
    core::Node c2;
    c2.text = "beta fact one beta fact two beta fact three beta fact four "
              "beta fact five beta fact six beta fact seven";
    c2.is_leaf = true;
    c2.own_embedding = make_emb({2.0F, 0.0F});
    t.add_node(std::move(c2));
    core::Node c3;
    c3.text = "gamma fact one gamma fact two gamma fact three gamma fact four "
              "gamma fact five gamma fact six gamma fact seven";
    c3.is_leaf = true;
    c3.own_embedding = make_emb({3.0F, 0.0F});
    t.add_node(std::move(c3));

    t.node(0).child_ids = {1, 2, 3};

    t.set_root(0);
    return t;
}

// P(0) with three leaf children whose texts are LONG (each ~58 estimate tokens, so
// the raw budget Σ ≈ 174): the SHIP-DEFAULT cap (kDefaultSummaryTokenCap = 100)
// engages — the real upper-tree scenario (M ≈ 150-325) where the contradictory
// budget line bit (rebuild #6: root and both depth-1 nodes truncated). Children
// are still sent full; only the output ask drops to the cap.
core::Tree make_over_cap_tree() {
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(p));

    core::Node c1;
    c1.text = "alpha fact one alpha fact two alpha fact three alpha fact four "
              "alpha fact five alpha fact six alpha fact seven alpha fact eight "
              "alpha fact nine alpha fact ten alpha fact eleven alpha fact twelve "
              "alpha fact thirteen alpha fact fourteen";
    c1.is_leaf = true;
    c1.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(c1));
    core::Node c2;
    c2.text = "beta fact one beta fact two beta fact three beta fact four "
              "beta fact five beta fact six beta fact seven beta fact eight "
              "beta fact nine beta fact ten beta fact eleven beta fact twelve "
              "beta fact thirteen beta fact fourteen";
    c2.is_leaf = true;
    c2.own_embedding = make_emb({2.0F, 0.0F});
    t.add_node(std::move(c2));
    core::Node c3;
    c3.text = "gamma fact one gamma fact two gamma fact three gamma fact four "
              "gamma fact five gamma fact six gamma fact seven gamma fact eight "
              "gamma fact nine gamma fact ten gamma fact eleven gamma fact twelve "
              "gamma fact thirteen gamma fact fourteen";
    c3.is_leaf = true;
    c3.own_embedding = make_emb({3.0F, 0.0F});
    t.add_node(std::move(c3));

    t.node(0).child_ids = {1, 2, 3};

    t.set_root(0);
    return t;
}

// Repeats `phrase` until the result is at least `target_chars` long — a compact
// way to build long, distinct child texts for the input-truncation fixture.
std::string repeat_phrase(const std::string &phrase, std::size_t target_chars) {
    std::string out;
    while (out.size() < target_chars) {
        out += phrase;
    }
    return out;
}

// A string of EXACTLY `n` characters (repeat `phrase`, then truncate) — lets a
// fixture pin an exact estimate_tokens count (estimate_tokens = max(1, n/4)).
std::string exact_text(const std::string &phrase, std::size_t n) {
    std::string out = repeat_phrase(phrase, n);
    out.resize(n);
    return out;
}

// P(0) with three leaf children: c1 and c2 are SHORT (~30 estimate tokens each),
// c3 is LONG (~300 estimate tokens), so the raw budget M_raw ≈ 360. The
// input-truncation arena (ADR-0017 §8): a small LLM context window must
// hard-truncate the children TEXTS (the inputs) to fit — greedy in child order,
// so c1 and c2 fit fully and c3 is the boundary child (truncated) — while the
// arena is unchanged.
core::Tree make_truncation_tree() {
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(p));

    core::Node c1;
    c1.text = repeat_phrase("alpha fact one two three four five six seven eight nine ten ", 120);
    c1.is_leaf = true;
    c1.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(c1));
    core::Node c2;
    c2.text = repeat_phrase("beta fact one two three four five six seven eight nine ten ", 120);
    c2.is_leaf = true;
    c2.own_embedding = make_emb({2.0F, 0.0F});
    t.add_node(std::move(c2));
    core::Node c3;
    c3.text = repeat_phrase("gamma fact one two three four five six seven eight nine ten ", 1200);
    c3.is_leaf = true;
    c3.own_embedding = make_emb({3.0F, 0.0F});
    t.add_node(std::move(c3));

    t.node(0).child_ids = {1, 2, 3};

    t.set_root(0);
    return t;
}

// P(0) with five leaf children: c1 = 30 tokens (120 chars), c2 = 40 tokens (160
// chars), c3/c4/c5 = 30 tokens each (120 chars), so the raw budget M_raw = 160.
// The input-truncation arena for the OMITTED-children path (ADR-0017 §8): a
// context window whose children budget exactly fits c1+c2 (70) leaves
// `remaining == 0` after child 2, so children 3-5 are OMITTED (empty strings
// pushed) — the boundary-child branch never fires. The arena is unchanged.
core::Tree make_omission_tree() {
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(p));

    core::Node c1;
    c1.text = exact_text("alpha fact one two three four five six seven eight nine ten ", 120);
    c1.is_leaf = true;
    c1.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(c1));
    core::Node c2;
    c2.text = exact_text("beta fact one two three four five six seven eight nine ten ", 160);
    c2.is_leaf = true;
    c2.own_embedding = make_emb({2.0F, 0.0F});
    t.add_node(std::move(c2));
    core::Node c3;
    c3.text = exact_text("gamma fact one two three four five six seven eight nine ten ", 120);
    c3.is_leaf = true;
    c3.own_embedding = make_emb({3.0F, 0.0F});
    t.add_node(std::move(c3));
    core::Node c4;
    c4.text = exact_text("delta fact one two three four five six seven eight nine ten ", 120);
    c4.is_leaf = true;
    c4.own_embedding = make_emb({4.0F, 0.0F});
    t.add_node(std::move(c4));
    core::Node c5;
    c5.text = exact_text("epsilon fact one two three four five six seven eight nine ten ", 120);
    c5.is_leaf = true;
    c5.own_embedding = make_emb({5.0F, 0.0F});
    t.add_node(std::move(c5));

    t.node(0).child_ids = {1, 2, 3, 4, 5};

    t.set_root(0);
    return t;
}
// the first call, P's text/own_embedding are updated, the prompt carries the labeled
// child summaries + budget line (and never dumps full subtrees), and the post-call
// fidelity/loss equal the canonical whole-tree DP.
// -----------------------------------------------------------------------------------
void run_basic_rewrite_reembed_dp() {
    core::Tree tree = make_summarize_tree();
    core::compute_fidelity_loss(tree, 2);  // canonical state (as in production)
    FakeEmbedder emb(2);
    emb.overrides["coherent parent summary"] = {3.5F, -1.5F};
    FakeLLM llm({maintain::ChatResult{.content = "coherent parent summary"}});

    const maintain::SummarizeResult res =
        maintain::summarize_subtree(tree, emb, llm, kDefaultOpts, 4);

    const std::size_t m = core::estimate_tokens(tree.node(5).text) +
                          core::estimate_tokens(tree.node(6).text) +
                          core::estimate_tokens(tree.node(7).text);

    CHECK(tree.node(4).text == "coherent parent summary", "P's summary must be the LLM draft",
          "basic");
    CHECK(emb_approx(tree.node(4).own_embedding, make_emb({3.5F, -1.5F})),
          "P's own_embedding must be the S1 re-embed of the final summary", "basic");
    CHECK(llm.call_count() == 1, "an in-budget draft must need exactly one call", "basic");
    CHECK(!res.truncated, "an in-budget draft must not be truncated", "basic");

    // Request shape: one system + one user message, temperature 0 (no wire bound).
    CHECK(llm.requests().size() == 1, "exactly one recorded request", "basic");
    const maintain::ChatParams req = llm.requests()[0];
    CHECK(req.messages.size() == 2 && req.messages[0].role == "system" &&
              req.messages[1].role == "user",
          "the request must carry one system + one user message", "basic");
    CHECK(req.temperature == 0.0F,
          "the summarization call must be temperature 0 (deterministic rewrite)", "basic");

    // C1 prompt shape: labeled child summaries, the budget line with the real M, and
    // the system prompt's rule-5 token cap.
    const std::string &user = req.messages[1].content;
    CHECK(contains(user, "Child 1: " + tree.node(5).text) &&
              contains(user, "Child 2: " + tree.node(6).text) &&
              contains(user, "Child 3: " + tree.node(7).text),
          "each child's summary must appear on its labeled line", "basic");
    const std::string budget_line = "Budget: children total \u2248 " + std::to_string(m) +
                                    " tokens; your summary must be \u2264 " + std::to_string(m) +
                                    " tokens.";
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
        const core::Node &a = tree.node(static_cast<core::NodeId>(i));
        const core::Node &b = recomputed.node(static_cast<core::NodeId>(i));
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
    FakeLLM llm({maintain::ChatResult{.content = "accepted"}});

    const maintain::SummarizeResult res = maintain::summarize_subtree(
        tree, emb, llm, maintain::SummarizeOptions{.epsilon = 0.4F, .k_anchor = 3, .alpha = 0.5F},
        0);

    CHECK(llm.call_count() == 1 && !res.truncated, "one in-budget call, no truncation", "epsilon");

    const std::string user = llm.requests()[0].messages[1].content;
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
    for (const core::NodeId leaf :
         {core::NodeId(4), core::NodeId(5), core::NodeId(6), core::NodeId(7)}) {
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
    FakeLLM llm({maintain::ChatResult{.content = "ok draft"}});

    const maintain::SummarizeResult res =
        maintain::summarize_subtree(tree, emb, llm, kDefaultOpts, 0);

    CHECK(llm.call_count() == 1 && !res.truncated, "one in-budget call, no truncation", "alpha");

    const std::string user = llm.requests()[0].messages[1].content;
    CHECK(contains(user, "Child 1: " + tree.node(1).text),
          "C's summary must be the single child line", "alpha");
    const std::string expected_anchors = "Anchors for child 1: " + tree.node(4).text + "; " +
                                         tree.node(5).text + "; " + tree.node(2).text;
    CHECK(contains(user, expected_anchors),
          "top-3 must be L1, L2 (tie -> lower arena id) then X1; X2 gated out", "alpha");
    CHECK(!contains(user, tree.node(3).text), "the α-ineligible X2 must never be an anchor",
          "alpha");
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
        FakeLLM llm({maintain::ChatResult{.content = "short ok"}});

        const maintain::SummarizeResult res =
            maintain::summarize_subtree(tree, emb, llm, kDefaultOpts, 0);

        CHECK(llm.call_count() == 1, "an in-budget draft must be accepted on the first call",
              "size-a");
        CHECK(!res.truncated, "an in-budget draft must not be truncated", "size-a");
        CHECK(tree.node(0).text == "short ok", "P's text must be the accepted first draft",
              "size-a");
    }

    // (b) Oversized first draft: exactly one re-prompt with the correction line.
    {
        core::Tree tree = make_size_tree();
        core::compute_fidelity_loss(tree, 2);
        FakeEmbedder emb(2);
        const std::string first =
            "this is a very long draft that definitely exceeds the token budget by a large margin";
        const std::string second = "tight now";
        FakeLLM llm(
            {maintain::ChatResult{.content = first}, maintain::ChatResult{.content = second}});

        const maintain::SummarizeResult res =
            maintain::summarize_subtree(tree, emb, llm, kDefaultOpts, 0);

        CHECK(llm.call_count() == 2, "an oversized draft must trigger exactly one re-prompt",
              "size-b");
        CHECK(!res.truncated, "the corrected draft fits: no hard truncation", "size-b");
        CHECK(tree.node(0).text == "tight now", "P's text must be the corrected second draft",
              "size-b");

        const std::size_t m =
            core::estimate_tokens(tree.node(1).text) + core::estimate_tokens(tree.node(2).text);
        const std::string correction = "Your previous response was " +
                                       std::to_string(core::estimate_tokens(first)) +
                                       " tokens; the limit is " + std::to_string(m) +
                                       ". Rewrite the summary so it is at most " +
                                       std::to_string(m) + " tokens, keeping the same coverage.";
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
        FakeLLM llm({maintain::ChatResult{.content = "way too long first draft with lots of words "
                                                     "exceeding the budget entirely"},
                     maintain::ChatResult{.content = "still far too long and exceeding the limit "
                                                     "again"}});

        const maintain::SummarizeResult res =
            maintain::summarize_subtree(tree, emb, llm, kDefaultOpts, 0);

        CHECK(llm.call_count() == 2, "the (E4) fallback must never make a third call", "size-c");
        CHECK(res.truncated, "two oversized drafts must hard-truncate", "size-c");
        const std::size_t m =
            core::estimate_tokens(tree.node(1).text) + core::estimate_tokens(tree.node(2).text);
        CHECK(core::estimate_tokens(tree.node(0).text) <= m,
              "the truncated summary must fit the budget M", "size-c");
        CHECK(tree.node(0).text == "still far",
              "truncation must cut at the last boundary before 4M+3 (deterministic)", "size-c");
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
        FakeLLM llm({maintain::ChatResult{.content = "whatever"}});
        const std::string before = tree.node(5).text;
        const bool threw = throws_logic_error(
            [&] { (void)maintain::summarize_subtree(tree, emb, llm, kDefaultOpts, 5); });
        CHECK(threw, "P being a leaf must throw std::logic_error", "fail-leaf");
        CHECK(llm.call_count() == 0, "the leaf-P guard must fire before any LLM call", "fail-leaf");
        CHECK(tree.node(5).text == before, "a rejected summarize must not mutate the tree",
              "fail-leaf");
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
        FakeLLM llm({maintain::ChatResult{.content = "whatever"}});
        const std::string before = tree.node(0).text;
        const bool threw = throws_logic_error(
            [&] { (void)maintain::summarize_subtree(tree, emb, llm, kDefaultOpts, 0); });
        CHECK(threw, "a childless internal P must throw std::logic_error", "fail-childless");
        CHECK(llm.call_count() == 0, "the childless-P guard must fire before any LLM call",
              "fail-childless");
        CHECK(tree.node(0).text == before, "a rejected summarize must not mutate the tree",
              "fail-childless");
    }

    // k_anchor == 0 -> std::invalid_argument.
    {
        core::Tree tree = make_summarize_tree();
        core::compute_fidelity_loss(tree, 2);
        FakeEmbedder emb(2);
        FakeLLM llm({maintain::ChatResult{.content = "whatever"}});
        const bool threw = throws_invalid_argument([&] {
            (void)maintain::summarize_subtree(
                tree, emb, llm,
                maintain::SummarizeOptions{.epsilon = 0.0F, .k_anchor = 0, .alpha = 0.5F}, 4);
        });
        CHECK(threw, "k_anchor == 0 must throw std::invalid_argument", "fail-k");
        CHECK(llm.call_count() == 0, "the k_anchor guard must fire before any LLM call", "fail-k");
    }

    // alpha == 0 and alpha == 1 -> std::invalid_argument.
    {
        core::Tree tree = make_summarize_tree();
        core::compute_fidelity_loss(tree, 2);
        FakeEmbedder emb(2);
        FakeLLM llm({maintain::ChatResult{.content = "whatever"}});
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
        CHECK(threw_zero && threw_one, "alpha outside (0, 1) must throw std::invalid_argument",
              "fail-alpha");
        CHECK(llm.call_count() == 0, "the alpha guard must fire before any LLM call", "fail-alpha");
    }

    // epsilon < 0 -> std::invalid_argument.
    {
        core::Tree tree = make_summarize_tree();
        core::compute_fidelity_loss(tree, 2);
        FakeEmbedder emb(2);
        FakeLLM llm({maintain::ChatResult{.content = "whatever"}});
        const bool threw = throws_invalid_argument([&] {
            (void)maintain::summarize_subtree(
                tree, emb, llm,
                maintain::SummarizeOptions{.epsilon = -1.0F, .k_anchor = 3, .alpha = 0.5F}, 4);
        });
        CHECK(threw, "epsilon < 0 must throw std::invalid_argument", "fail-eps");
        CHECK(llm.call_count() == 0, "the epsilon guard must fire before any LLM call", "fail-eps");
    }

    // A child of P with an unset (empty) own_embedding -> std::logic_error.
    {
        core::Tree tree = make_summarize_tree();
        core::compute_fidelity_loss(tree, 2);
        tree.node(5).own_embedding = core::Embedding{};  // corrupt b1's embedding
        FakeEmbedder emb(2);
        FakeLLM llm({maintain::ChatResult{.content = "whatever"}});
        const std::string before = tree.node(4).text;
        const bool threw = throws_logic_error(
            [&] { (void)maintain::summarize_subtree(tree, emb, llm, kDefaultOpts, 4); });
        CHECK(threw, "a child with unset own_embedding must throw std::logic_error",
              "fail-child-emb");
        CHECK(llm.call_count() == 0,
              "the child-embedding boundary pass must run before any LLM call", "fail-child-emb");
        CHECK(tree.node(4).text == before, "a rejected summarize must not mutate the tree",
              "fail-child-emb");
    }

    // Embedder returns a wrong-size vector for the final draft -> std::logic_error
    // AFTER the LLM call but BEFORE any mutation (mutation is post-success).
    {
        core::Tree tree = make_summarize_tree();
        core::compute_fidelity_loss(tree, 2);
        FakeEmbedder emb(2);
        emb.overrides["draft text"] = {1.0F, 0.0F, 9.0F};  // size 3 != dim() 2
        FakeLLM llm({maintain::ChatResult{.content = "draft text"}});
        const std::string before_text = tree.node(4).text;
        const core::Embedding before_emb = tree.node(4).own_embedding;
        const bool threw = throws_logic_error(
            [&] { (void)maintain::summarize_subtree(tree, emb, llm, kDefaultOpts, 4); });
        CHECK(threw, "a wrong-size re-embed must throw std::logic_error", "fail-dim");
        CHECK(llm.call_count() == 1,
              "the re-embed happens after the successful draft: one LLM call occurred", "fail-dim");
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
    bool truncated = false;
};

OverflowOutcome run_size_overflow_scenario() {
    core::Tree tree = make_size_tree();
    core::compute_fidelity_loss(tree, 2);
    FakeEmbedder emb(2);
    FakeLLM llm({maintain::ChatResult{.content = "way too long first draft with lots of words "
                                                 "exceeding the budget entirely"},
                 maintain::ChatResult{.content = "still far too long and exceeding the limit "
                                                 "again"}});
    const maintain::SummarizeResult res =
        maintain::summarize_subtree(tree, emb, llm, kDefaultOpts, 0);
    return {tree.node(0).text, res.truncated};
}

void run_truncation_determinism() {
    const OverflowOutcome first = run_size_overflow_scenario();
    const OverflowOutcome second = run_size_overflow_scenario();
    CHECK(first.truncated, "the scenario must be a truncation scenario", "determinism");
    CHECK(first.text == second.text, "two identical runs must produce the same final summary",
          "determinism");
    CHECK(first.truncated == second.truncated,
          "two identical runs must agree on the truncated flag", "determinism");
}

// -----------------------------------------------------------------------------------
// (7) Soft output budget (C1-cap; future-work item 12): opts.summary_token_cap is
// an OUTPUT ask, not an input truncation. When the raw children total Σ exceeds
// the cap, the children are still sent FULL and the budget line's context clause
// keeps the raw Σ, but its REQUIREMENT clause — like system rule 5 — drops to
// the cap: the soft ask must match what (E4) enforces.
// -----------------------------------------------------------------------------------
void run_token_cap_engaged() {
    // (a) cap < Σ: full child texts, raw-Σ context clause, capped requirement + rule.
    {
        core::Tree tree = make_cap_tree();
        core::compute_fidelity_loss(tree, 2);
        FakeEmbedder emb(2);
        FakeLLM llm({maintain::ChatResult{.content = "concise summary"}});

        const maintain::SummarizeResult res = maintain::summarize_subtree(
            tree, emb, llm,
            maintain::SummarizeOptions{
                .epsilon = 0.0F, .k_anchor = 3, .alpha = 0.5F, .summary_token_cap = kCapTokens},
            0);

        CHECK(llm.call_count() == 1, "an in-budget draft needs exactly one call", "cap-a");
        CHECK(!res.truncated,
              "an in-budget draft against the capped output budget is never "
              "truncated",
              "cap-a");
        CHECK(tree.node(0).text == "concise summary", "P's summary must be the accepted draft",
              "cap-a");

        const std::size_t raw_m = core::estimate_tokens(tree.node(1).text) +
                                  core::estimate_tokens(tree.node(2).text) +
                                  core::estimate_tokens(tree.node(3).text);
        CHECK(raw_m > kCapTokens, "fixture sanity: the raw children total must exceed the cap",
              "cap-a");
        const std::string user = llm.requests()[0].messages[1].content;
        const std::string budget_line = "Budget: children total \u2248 " + std::to_string(raw_m) +
                                        " tokens; your summary must be \u2264 " +
                                        std::to_string(kCapTokens) + " tokens.";
        CHECK(contains(user, budget_line),
              "the budget line must state the EFFECTIVE output budget (the cap) — "
              "the context clause keeps the raw children total",
              "cap-a");
        CHECK(contains(user, "children total \u2248 " + std::to_string(raw_m) + " tokens;"),
              "the children-total context clause must keep the raw Σ", "cap-a");
        for (const core::NodeId child_id : {core::NodeId(1), core::NodeId(2), core::NodeId(3)}) {
            CHECK(contains(user, tree.node(child_id).text),
                  "every child's text must appear FULL — the cap never truncates "
                  "inputs",
                  "cap-a");
        }
        CHECK(contains(llm.requests()[0].messages[0].content,
                       "no more than " + std::to_string(kCapTokens) + " tokens."),
              "Rule 5's output rule must ask for the cap", "cap-a");
    }

    // The capped run's user content must differ from the uncapped run's in the
    // budget line's REQUIREMENT clause only — the cap is an OUTPUT ask, never an
    // input filter, so the children-total context clause stays byte-identical.
    {
        core::Tree tree_capped = make_cap_tree();
        core::Tree tree_uncapped = make_cap_tree();
        core::compute_fidelity_loss(tree_capped, 2);
        core::compute_fidelity_loss(tree_uncapped, 2);
        FakeEmbedder emb_capped(2);
        FakeEmbedder emb_uncapped(2);
        FakeLLM llm_capped({maintain::ChatResult{.content = "concise summary"}});
        FakeLLM llm_uncapped({maintain::ChatResult{.content = "concise summary"}});
        (void)maintain::summarize_subtree(
            tree_capped, emb_capped, llm_capped,
            maintain::SummarizeOptions{
                .epsilon = 0.0F, .k_anchor = 3, .alpha = 0.5F, .summary_token_cap = kCapTokens},
            0);
        (void)maintain::summarize_subtree(tree_uncapped, emb_uncapped, llm_uncapped, kDefaultOpts,
                                          0);
        CHECK(llm_capped.requests()[0].messages[1].content !=
                  llm_uncapped.requests()[0].messages[1].content,
              "the engaged cap must rewrite the budget line's requirement clause "
              "in the user content",
              "cap-a");
        const std::size_t raw_m = core::estimate_tokens(tree_capped.node(1).text) +
                                  core::estimate_tokens(tree_capped.node(2).text) +
                                  core::estimate_tokens(tree_capped.node(3).text);
        const std::string context = "children total \u2248 " + std::to_string(raw_m) + " tokens;";
        CHECK(contains(llm_capped.requests()[0].messages[1].content, context) &&
                  contains(llm_uncapped.requests()[0].messages[1].content, context),
              "both runs must keep the raw-Σ context clause byte-identical — only "
              "the requirement clause differs",
              "cap-a");
        CHECK(llm_capped.requests()[0].messages[0].content !=
                  llm_uncapped.requests()[0].messages[0].content,
              "the system rule's output budget must differ when the cap engages", "cap-a");
    }

    // (b) tiny cap (below the child count): still no input truncation — the soft
    // semantics have no degenerate regime; the child count is irrelevant.
    {
        core::Tree tree = make_cap_tree();
        core::compute_fidelity_loss(tree, 2);
        FakeEmbedder emb(2);
        FakeLLM llm({maintain::ChatResult{.content = "ok"}});

        (void)maintain::summarize_subtree(
            tree, emb, llm,
            maintain::SummarizeOptions{
                .epsilon = 0.0F, .k_anchor = 3, .alpha = 0.5F, .summary_token_cap = 2},
            0);

        CHECK(llm.call_count() == 1, "a tiny cap still needs exactly one in-budget call",
              "cap-tiny");
        const std::string user = llm.requests()[0].messages[1].content;
        for (const core::NodeId child_id : {core::NodeId(1), core::NodeId(2), core::NodeId(3)}) {
            CHECK(contains(user, tree.node(child_id).text),
                  "a cap below the child count must STILL send every child's text "
                  "full",
                  "cap-tiny");
        }
        CHECK(contains(llm.requests()[0].messages[0].content, "no more than 2 tokens."),
              "Rule 5 must ask for the tiny cap", "cap-tiny");
    }

    // (c) NEW contract: the cap is SOFT-ONLY. A draft over the cap (20) but under
    // the raw children total M (~79) must be COMMITTED AS-IS — the cap never fires
    // (E4), never re-prompts, never truncates. The second scripted response exists
    // only so the OLD cap-keyed code completes instead of throwing on call #2; the
    // new contract must never consume it (exactly 1 call is asserted below).
    {
        core::Tree tree = make_cap_tree();
        core::compute_fidelity_loss(tree, 2);
        FakeEmbedder emb(2);
        const std::string over_cap_under_m =
            "this draft exceeds the soft cap of twenty tokens yet stays comfortably under "
            "the raw children total of the fixture";
        FakeLLM llm({maintain::ChatResult{.content = over_cap_under_m},
                     maintain::ChatResult{.content = "concise summary"}});

        const maintain::SummarizeResult res = maintain::summarize_subtree(
            tree, emb, llm,
            maintain::SummarizeOptions{
                .epsilon = 0.0F, .k_anchor = 3, .alpha = 0.5F, .summary_token_cap = kCapTokens},
            0);

        const std::size_t raw_m = core::estimate_tokens(tree.node(1).text) +
                                  core::estimate_tokens(tree.node(2).text) +
                                  core::estimate_tokens(tree.node(3).text);
        CHECK(core::estimate_tokens(over_cap_under_m) > kCapTokens &&
                  core::estimate_tokens(over_cap_under_m) <= raw_m,
              "fixture sanity: the draft must exceed the cap yet fit the raw children "
              "total M",
              "cap-commit");
        CHECK(llm.call_count() == 1,
              "a draft over the soft cap but under M must be committed with exactly "
              "one call — the cap is an ask, never an (E4) trigger",
              "cap-commit");
        CHECK(tree.node(0).text == over_cap_under_m,
              "an over-cap-under-M draft must be committed AS-IS, untruncated", "cap-commit");
        CHECK(!res.truncated, "the cap must never trigger hard truncation", "cap-commit");
        for (const maintain::ChatParams &req : llm.requests()) {
            CHECK(!contains(req.messages[1].content, "Rewrite the summary so it is at most"),
                  "no request may carry an (E4) correction line — the cap is soft-only",
                  "cap-commit");
        }
    }
}

// The exact pre-cap C1 user content for make_epsilon_tree under ε = 0.4: child 1's
// line + its ε-gated anchor block, child 2's line (sub-ε: no anchors), then the
// budget line over the raw M = 4 + 4 = 8 tokens ("cluster one fact" and "cluster
// two fact" are 16 chars each). Pinned byte-for-byte by the cap-off and
// cap-ceiling tests.
std::string epsilon_expected_prompt() {
    return "Child 1: cluster one fact\n"
           "Anchors for child 1: L1 fact\n"
           "Child 2: cluster two fact\n"
           "Budget: children total \u2248 8 tokens; your summary must be \u2264 "
           "8 tokens.\n";
}

// -----------------------------------------------------------------------------------
// (8) Soft output budget off (C1-cap): opts.summary_token_cap = 0 must be
// byte-identical to the pre-cap prompt — the full user content is pinned exactly
// (child lines + ε-gated anchor block + budget line).
// -----------------------------------------------------------------------------------
void run_token_cap_off_byte_identical() {
    // Ship-default pin: the field default is the shared 100-token constant; the
    // explicit cap=0 below pins the OFF path (raw M as the output budget).
    CHECK(maintain::kDefaultSummaryTokenCap == 100,
          "the ship-default soft output budget must be 100 tokens", "cap-default");
    CHECK(maintain::SummarizeOptions{}.summary_token_cap == maintain::kDefaultSummaryTokenCap,
          "the field default must be the shared constant", "cap-default");

    core::Tree tree = make_epsilon_tree();
    // Hand-set fidelity — NO compute_fidelity_loss before the call.
    tree.node(1).fidelity = {0.5F, 0.0F};  // C1: ||fidelity|| = 0.5 ≥ ε = 0.4 -> anchors
    tree.node(3).fidelity = {0.1F, 0.0F};  // C2: ||fidelity|| = 0.1 < ε = 0.4 -> no walk
    tree.node(2).fidelity = {0.0F, 0.0F};
    tree.node(4).fidelity = {0.0F, 0.0F};
    tree.node(0).fidelity = {0.0F, 0.0F};
    FakeEmbedder emb(2);
    FakeLLM llm({maintain::ChatResult{.content = "accepted"}});

    const maintain::SummarizeResult res = maintain::summarize_subtree(
        tree, emb, llm,
        maintain::SummarizeOptions{
            .epsilon = 0.4F, .k_anchor = 3, .alpha = 0.5F, .summary_token_cap = 0},
        0);

    CHECK(llm.call_count() == 1, "cap=0 must keep the pre-cap call count", "cap-off");
    CHECK(!res.truncated, "cap=0 must keep the pre-cap truncation behavior", "cap-off");
    CHECK(llm.requests()[0].messages[1].content == epsilon_expected_prompt(),
          "cap=0 must reproduce the pre-cap prompt byte-for-byte", "cap-off");
    CHECK(contains(llm.requests()[0].messages[0].content, "no more than 8 tokens."),
          "cap=0: Rule 5's limit must stay the raw M", "cap-off");
}

// -----------------------------------------------------------------------------------
// (9) Soft output budget as a ceiling (C1-cap): when the raw Σ already fits the
// cap, the prompt must be byte-identical to the uncapped run — the cap never
// floors a small node up.
// -----------------------------------------------------------------------------------
void run_token_cap_ceiling() {
    core::Tree tree = make_epsilon_tree();
    // Hand-set fidelity — NO compute_fidelity_loss before the call.
    tree.node(1).fidelity = {0.5F, 0.0F};
    tree.node(3).fidelity = {0.1F, 0.0F};
    tree.node(2).fidelity = {0.0F, 0.0F};
    tree.node(4).fidelity = {0.0F, 0.0F};
    tree.node(0).fidelity = {0.0F, 0.0F};
    FakeEmbedder emb(2);
    FakeLLM llm({maintain::ChatResult{.content = "accepted"}});

    (void)maintain::summarize_subtree(
        tree, emb, llm,
        maintain::SummarizeOptions{
            .epsilon = 0.4F, .k_anchor = 3, .alpha = 0.5F, .summary_token_cap = 100},
        0);

    CHECK(llm.requests()[0].messages[1].content == epsilon_expected_prompt(),
          "a cap above the raw Σ must leave the prompt byte-identical (a ceiling, "
          "not a floor)",
          "cap-ceiling");
    CHECK(contains(llm.requests()[0].messages[1].content, tree.node(1).text),
          "a small node's full child texts must pass through verbatim", "cap-ceiling");
    CHECK(contains(llm.requests()[0].messages[0].content, "no more than 8 tokens."),
          "a cap above the raw Σ must leave Rule 5 at the raw M (a ceiling, not a "
          "floor)",
          "cap-ceiling");
}

// -----------------------------------------------------------------------------------
// (10) (E4) keyed to the raw children total M (NEW contract): with the soft cap
// engaged, a first draft OVER M triggers exactly one corrective re-prompt whose
// correction line names M — never the cap. The cap is a prompt ask only; the (E4)
// size check compares against M and M alone.
// -----------------------------------------------------------------------------------
void run_draft_over_m_fires_e4_naming_m() {
    core::Tree tree = make_cap_tree();
    core::compute_fidelity_loss(tree, 2);
    FakeEmbedder emb(2);
    const std::string first =
        "this is an extremely verbose first draft that far exceeds the raw children "
        "total of the fixture by a wide margin "
        "this is an extremely verbose first draft that far exceeds the raw children "
        "total of the fixture by a wide margin "
        "so it clearly needs the corrective re-prompt to bring it down to "
        "size before it can be committed as the new parent summary "
        "of this subtree in the knowledge base";
    const std::string second = "short and tight";
    FakeLLM llm({maintain::ChatResult{.content = first}, maintain::ChatResult{.content = second}});

    const maintain::SummarizeResult res = maintain::summarize_subtree(
        tree, emb, llm,
        maintain::SummarizeOptions{
            .epsilon = 0.0F, .k_anchor = 3, .alpha = 0.5F, .summary_token_cap = kCapTokens},
        0);

    const std::size_t raw_m = core::estimate_tokens(tree.node(1).text) +
                              core::estimate_tokens(tree.node(2).text) +
                              core::estimate_tokens(tree.node(3).text);
    CHECK(core::estimate_tokens(first) > raw_m,
          "fixture sanity: the first draft must exceed the raw children total M", "cap-m-e4");
    CHECK(llm.call_count() == 2, "a draft over M must trigger exactly one (E4) re-prompt",
          "cap-m-e4");
    CHECK(tree.node(0).text == second, "the corrected second draft must be committed", "cap-m-e4");
    CHECK(!res.truncated, "the corrected draft fits M: no hard truncation", "cap-m-e4");
    CHECK(contains(llm.requests()[1].messages[1].content,
                   "at most " + std::to_string(raw_m) + " tokens"),
          "the (E4) correction line must name the raw children total M — never the "
          "cap",
          "cap-m-e4");
}

// -----------------------------------------------------------------------------------
// (11) Soft output budget determinism (C1-cap): two identical capped runs assemble
// byte-identical prompts and agree on every outcome.
// -----------------------------------------------------------------------------------
struct CapOutcome {
    std::string user_content;
    bool truncated = false;
};

CapOutcome run_token_cap_scenario() {
    core::Tree tree = make_cap_tree();
    core::compute_fidelity_loss(tree, 2);
    FakeEmbedder emb(2);
    FakeLLM llm({maintain::ChatResult{.content = "concise summary"}});
    const maintain::SummarizeResult res = maintain::summarize_subtree(
        tree, emb, llm,
        maintain::SummarizeOptions{
            .epsilon = 0.0F, .k_anchor = 3, .alpha = 0.5F, .summary_token_cap = kCapTokens},
        0);
    return {llm.requests()[0].messages[1].content, res.truncated};
}

void run_token_cap_determinism() {
    const CapOutcome first = run_token_cap_scenario();
    const CapOutcome second = run_token_cap_scenario();
    CHECK(first.user_content == second.user_content,
          "two identical capped runs must assemble byte-identical prompts", "cap-determinism");
    CHECK(first.truncated == second.truncated,
          "two identical capped runs must agree on the truncated flag", "cap-determinism");
}

// -----------------------------------------------------------------------------------
// (12) draft-vs-summarize parity (Phase 2 split): summarize_subtree on one fixture
// and summarize_draft on an identical fixture (same scripted LLM) must agree on the
// final text, the truncated flag, a BIT-EXACT final embedding, and the LLM call
// sequence and count. summarize_draft must leave its tree unmutated.
// -----------------------------------------------------------------------------------
struct ParityOutcome {
    maintain::SummarizeResult result;
    maintain::SummarizeDraft draft;
    std::string committed_text;
    core::Embedding committed_embedding;
    std::string draft_tree_text;  // P's text on the summarize_draft side (must be untouched)
    bool draft_tree_dp_untouched =
        false;  // P + children fidelity/loss unchanged by the draft phase
    std::size_t subtree_calls = 0;
    std::size_t draft_calls = 0;
    std::vector<maintain::ChatParams> subtree_requests;
    std::vector<maintain::ChatParams> draft_requests;
};

bool requests_identical(const std::vector<maintain::ChatParams> &a,
                        const std::vector<maintain::ChatParams> &b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].temperature != b[i].temperature || a[i].messages.size() != b[i].messages.size()) {
            return false;
        }
        for (std::size_t j = 0; j < a[i].messages.size(); ++j) {
            if (a[i].messages[j].role != b[i].messages[j].role ||
                a[i].messages[j].content != b[i].messages[j].content) {
                return false;
            }
        }
    }
    return true;
}

// Element-wise role/content equality of two message lists (ChatMessage has no
// operator==, so the comparison is explicit).
bool messages_identical(const std::vector<maintain::ChatMessage> &a,
                        const std::vector<maintain::ChatMessage> &b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].role != b[i].role || a[i].content != b[i].content) {
            return false;
        }
    }
    return true;
}

ParityOutcome run_draft_parity(const std::vector<maintain::ChatResult> &script) {
    core::Tree subtree_tree = make_size_tree();
    core::Tree draft_tree = make_size_tree();
    core::compute_fidelity_loss(subtree_tree, 2);
    core::compute_fidelity_loss(draft_tree, 2);
    FakeEmbedder emb_subtree(2);
    FakeEmbedder emb_draft(2);
    FakeLLM llm_subtree(script);
    FakeLLM llm_draft(script);

    // Snapshot P's and both children's DP state before the draft phase so the
    // non-mutation intent is explicit: the read-only phase must leave every
    // fidelity/loss value bit-identical.
    const std::vector<float> p_fidelity = draft_tree.node(0).fidelity;
    const float p_loss = draft_tree.node(0).loss;
    const std::vector<float> c1_fidelity = draft_tree.node(1).fidelity;
    const float c1_loss = draft_tree.node(1).loss;
    const std::vector<float> c2_fidelity = draft_tree.node(2).fidelity;
    const float c2_loss = draft_tree.node(2).loss;

    ParityOutcome out;
    out.result =
        maintain::summarize_subtree(subtree_tree, emb_subtree, llm_subtree, kDefaultOpts, 0);
    out.draft = maintain::summarize_draft(draft_tree, emb_draft, llm_draft, kDefaultOpts, 0);
    out.committed_text = subtree_tree.node(0).text;
    out.committed_embedding = subtree_tree.node(0).own_embedding;
    out.draft_tree_text = draft_tree.node(0).text;
    out.draft_tree_dp_untouched =
        draft_tree.node(0).fidelity == p_fidelity && draft_tree.node(0).loss == p_loss &&
        draft_tree.node(1).fidelity == c1_fidelity && draft_tree.node(1).loss == c1_loss &&
        draft_tree.node(2).fidelity == c2_fidelity && draft_tree.node(2).loss == c2_loss;
    out.subtree_calls = llm_subtree.call_count();
    out.draft_calls = llm_draft.call_count();
    out.subtree_requests = llm_subtree.requests();
    out.draft_requests = llm_draft.requests();
    return out;
}

void run_draft_subtree_parity() {
    // (a) In-budget draft: one call, no truncation.
    {
        const ParityOutcome out = run_draft_parity({maintain::ChatResult{.content = "short ok"}});
        CHECK(out.draft.text == out.committed_text, "draft text must equal the committed P.text",
              "parity-a");
        CHECK(out.draft.truncated == out.result.truncated && !out.result.truncated,
              "draft and summarize must agree on the truncated flag", "parity-a");
        CHECK(out.draft.embedding == out.committed_embedding.values,
              "draft embedding must equal P.own_embedding BIT-EXACTLY", "parity-a");
        CHECK(out.subtree_calls == out.draft_calls && out.subtree_calls == 1,
              "both paths must make exactly the same LLM calls", "parity-a");
        CHECK(out.draft_tree_text == "P", "summarize_draft must leave the tree unmutated",
              "parity-a");
        CHECK(out.draft_tree_dp_untouched,
              "summarize_draft must leave P's and every child's fidelity/loss "
              "bit-identical",
              "parity-a");
        CHECK(requests_identical(out.subtree_requests, out.draft_requests),
              "both paths must send byte-identical LLM requests", "parity-a");
    }

    // (b) Correction re-prompt: first draft over budget, second under.
    {
        const std::string first =
            "this is a very long draft that definitely exceeds the token budget by a large margin";
        const std::string second = "tight now";
        const ParityOutcome out = run_draft_parity(
            {maintain::ChatResult{.content = first}, maintain::ChatResult{.content = second}});
        CHECK(out.draft.text == out.committed_text && out.committed_text == second,
              "the corrected second draft must be the final text on both paths", "parity-b");
        CHECK(out.draft.truncated == out.result.truncated && !out.result.truncated,
              "a corrected draft must not be truncated on either path", "parity-b");
        CHECK(out.draft.embedding == out.committed_embedding.values,
              "draft embedding must equal P.own_embedding BIT-EXACTLY", "parity-b");
        CHECK(out.subtree_calls == out.draft_calls && out.subtree_calls == 2,
              "both paths must make exactly the same two LLM calls", "parity-b");
        CHECK(requests_identical(out.subtree_requests, out.draft_requests),
              "both paths must send byte-identical LLM requests (correction line "
              "included)",
              "parity-b");
    }

    // (c) Hard truncation: both drafts over the budget.
    {
        const std::string first =
            "way too long first draft with lots of words exceeding the budget entirely";
        const std::string second = "still far too long and exceeding the limit again";
        const ParityOutcome out = run_draft_parity(
            {maintain::ChatResult{.content = first}, maintain::ChatResult{.content = second}});
        CHECK(out.draft.text == out.committed_text && out.committed_text == "still far",
              "the deterministic truncation must be identical on both paths", "parity-c");
        CHECK(out.draft.truncated == out.result.truncated && out.result.truncated,
              "two oversized drafts must hard-truncate on both paths", "parity-c");
        CHECK(out.draft.embedding == out.committed_embedding.values,
              "draft embedding must equal P.own_embedding BIT-EXACTLY", "parity-c");
        CHECK(out.subtree_calls == out.draft_calls && out.subtree_calls == 2,
              "both paths must make exactly the same two LLM calls", "parity-c");
        CHECK(requests_identical(out.subtree_requests, out.draft_requests),
              "both paths must send byte-identical LLM requests", "parity-c");
    }
}

// -----------------------------------------------------------------------------------
// (13) commit_summarize Subtree-scope seam (Phase 2 split): the commit writes
// P.text + P.own_embedding from the draft, recomputes P's subtree bit-identically
// to a whole-tree pass, leaves an ANCESTOR's fidelity/loss untouched (the
// staleness contract), and rejects a wrong-size draft embedding with the original
// logic_error message.
// -----------------------------------------------------------------------------------
void run_commit_subtree_scope() {
    // Build the draft read-only over a DP-consistent fixture (P = 1 under root 0).
    core::Tree draft_tree = make_commit_subtree_tree();
    core::compute_fidelity_loss(draft_tree, 2);
    FakeEmbedder emb(2);
    emb.overrides["P summary"] = {1.25F, 0.5F};
    FakeLLM llm({maintain::ChatResult{.content = "P summary"}});
    const maintain::SummarizeDraft draft =
        maintain::summarize_draft(draft_tree, emb, llm, kDefaultOpts, 1);
    CHECK(draft.text == "P summary", "the draft must be the scripted in-budget text",
          "subtree-seam");
    CHECK(draft.embedding == std::vector<float>({1.25F, 0.5F}),
          "the draft must carry the overridden embedding", "subtree-seam");

    // Commit tree: the same fixture, but the ANCESTOR's fidelity/loss is a
    // sentinel a Subtree-scope commit must leave untouched.
    core::Tree tree = make_commit_subtree_tree();
    tree.node(0).fidelity = {42.0F, -7.0F};
    tree.node(0).loss = 123.5F;

    maintain::SummarizeDraft to_commit = draft;  // copy: commit moves from it
    maintain::commit_summarize(tree, core::NodeId(1), std::move(to_commit), 2,
                               maintain::SummarizeDpScope::Subtree);

    // (1) P's text + own_embedding written from the draft.
    CHECK(tree.node(1).text == draft.text, "P.text must be the draft's final text", "subtree-seam");
    CHECK(tree.node(1).own_embedding.values == draft.embedding,
          "P.own_embedding must be the draft's embedding, bit-exact", "subtree-seam");

    // (2) P's subtree fidelity/loss bit-identical to an independent whole-tree
    // pass over the same final state (same post-order recurrence, same floats).
    core::Tree recomputed = make_commit_subtree_tree();
    recomputed.node(1).text = draft.text;
    recomputed.node(1).own_embedding = make_emb(draft.embedding);
    core::compute_fidelity_loss(recomputed, 2);
    for (const core::NodeId in_subtree : {core::NodeId(1), core::NodeId(2), core::NodeId(3)}) {
        CHECK(tree.node(in_subtree).fidelity == recomputed.node(in_subtree).fidelity,
              "a Subtree commit must store the same fidelity as the whole-tree DP, "
              "bit-for-bit",
              "subtree-seam");
        CHECK(tree.node(in_subtree).loss == recomputed.node(in_subtree).loss,
              "a Subtree commit must store the same loss as the whole-tree DP, "
              "bit-for-bit",
              "subtree-seam");
    }

    // (3) The ancestor (root 0) is OUTSIDE P's subtree: its fidelity/loss must
    // stay exactly the sentinel — stale by contract until a later pass.
    CHECK(tree.node(0).fidelity == std::vector<float>({42.0F, -7.0F}),
          "an ancestor's fidelity must be left untouched by a Subtree commit", "subtree-seam");
    CHECK(tree.node(0).loss == 123.5F,
          "an ancestor's loss must be left untouched by a Subtree commit", "subtree-seam");

    // (4) A wrong-size draft embedding must throw the original logic_error
    // message (the pre-split commit message, unchanged).
    maintain::SummarizeDraft bad = draft;
    bad.embedding = {1.0F, 2.0F, 3.0F};  // size 3 != d_emb 2
    bool caught_original = false;
    try {
        maintain::commit_summarize(tree, core::NodeId(1), std::move(bad), 2,
                                   maintain::SummarizeDpScope::Subtree);
    } catch (const std::logic_error &error) {
        caught_original = contains(error.what(), "embedder returned 3 floats but dim()=2");
    }
    CHECK(caught_original,
          "a wrong-size draft embedding must throw the original logic_error message",
          "subtree-seam");
}

// -----------------------------------------------------------------------------------
// (14) Reasoning-model blank content (deepseek-v4-flash contract): thinking is
// FREE to run unbounded — the client NEVER sends a hard max_tokens (the wire
// pin — "no max_tokens key in the request body" — lives in
// openai_compatible_llm_test), so the endpoint always returns a complete
// answer and the ALGORITHM is the only truncator. content is the ONLY summary
// source — reasoning_content (ChatResult.reasoning) is captured by the client
// for wire fidelity and diagnostics but is NEVER used as summary text (thinking
// is not a draft). The draft phase must (a) retry ONCE with an IDENTICAL
// request (same messages, no bound to raise) when the first response's content
// is blank, (b) run the (E4) size check on the retried content, and (c) commit
// the residual empty draft WITHOUT throwing (no fail-loud).
// -----------------------------------------------------------------------------------
void run_blank_content_retries_identically() {
    // content "" AND reasoning "": the draft phase must retry ONCE with an
    // IDENTICAL request (same messages, same temperature — there is no bound to
    // raise); the second call's content is committed.
    core::Tree tree = make_cap_tree();
    core::compute_fidelity_loss(tree, 2);
    FakeEmbedder emb(2);
    const std::string second_content =
        "The quarterly report summarized the team's budget review findings.";
    FakeLLM llm({maintain::ChatResult{.content = "", .reasoning = ""},
                 maintain::ChatResult{.content = second_content, .reasoning = "whatever"}});

    const maintain::SummarizeResult res =
        maintain::summarize_subtree(tree, emb, llm, kDefaultOpts, 0);

    const std::vector<maintain::ChatParams> reqs = llm.requests();
    CHECK(llm.call_count() == 2, "an empty first response must trigger exactly one retry",
          "blank-retry");
    // Unconditional: call_count() == 2 is asserted above and requests_ is pushed
    // under the same lock before the counter increments, so reqs.size() == 2 is
    // guaranteed — a silent guard here could never fire.
    CHECK(messages_identical(reqs[1].messages, reqs[0].messages),
          "the retry must send the SAME messages — no correction line, no bound "
          "to raise",
          "blank-retry");
    CHECK(requests_identical({reqs[0]}, {reqs[1]}),
          "the retry must be an IDENTICAL request (no bound to raise)", "blank-retry");
    CHECK(!res.truncated, "the retried draft fits: no hard truncation", "blank-retry");
    CHECK(tree.node(0).text == second_content,
          "the committed text must be the second call's content", "blank-retry");
    CHECK(emb.embedded_texts.size() == 1 && emb.embedded_texts[0] == second_content,
          "the second call's content must be what gets embedded (S1)", "blank-retry");
}

void run_blank_content_twice_commits_empty() {
    // BOTH calls come back empty (content and reasoning): the residual empty
    // draft is committed WITHOUT throwing — the explicit NO-FAIL-LOUD contract,
    // so a maintenance pass never dies on a model whose response exceeds the
    // raw children total M.
    core::Tree tree = make_size_tree();
    core::compute_fidelity_loss(tree, 2);
    FakeEmbedder emb(2);
    FakeLLM llm({maintain::ChatResult{.content = "", .reasoning = ""},
                 maintain::ChatResult{.content = "", .reasoning = ""}});

    bool threw = false;
    try {
        (void)maintain::summarize_subtree(tree, emb, llm, kDefaultOpts, 0);
    } catch (...) {
        threw = true;
    }
    CHECK(!threw, "two empty responses must NOT throw (no fail-loud)", "blank-empty");
    CHECK(tree.node(0).text.empty(), "the residual empty draft must be committed, not rejected",
          "blank-empty");
    CHECK(llm.call_count() == 2,
          "the identical-request retry must happen even when both calls come back empty",
          "blank-empty");
}

void run_first_call_has_no_max_tokens() {
    // The first (and only) call carries NO transport bound: the length
    // constraint is ONLY the soft ask in the prompt, and the ALGORITHM is the
    // only truncator. ChatParams.max_tokens is a plain value that the GREEN
    // phase removes, so the absence pin lives at the WIRE level in
    // openai_compatible_llm_test (the request body must not contain the
    // "max_tokens" key); here the recorded request must be the minimal
    // {temperature 0, system + user} shape — with no bound, there is nothing
    // the retry could raise.
    core::Tree tree = make_size_tree();
    core::compute_fidelity_loss(tree, 2);
    FakeEmbedder emb(2);
    FakeLLM llm({maintain::ChatResult{.content = "short ok", .reasoning = "thinking first"}});

    (void)maintain::summarize_subtree(tree, emb, llm, kDefaultOpts, 0);

    CHECK(llm.call_count() == 1, "a non-empty in-budget draft must need exactly one call",
          "first-bound");
    const std::vector<maintain::ChatParams> reqs = llm.requests();
    CHECK(reqs.size() == 1, "exactly one recorded request", "first-bound");
    CHECK(reqs[0].temperature == 0.0F && reqs[0].messages.size() == 2 &&
              reqs[0].messages[0].role == "system" && reqs[0].messages[1].role == "user",
          "the first call must be the plain {temperature 0, system + user} request", "first-bound");
}

void run_blank_retry_truncates_over_budget() {
    // Retry text over the raw children total M (NEW contract): call1 blank (no
    // content), call2 content well over M — the retry's recovered text goes
    // straight to deterministic hard truncation at 4·M + 3 chars (no third call,
    // no E4 re-prompt; the cap is an ask, not a truncation bound).
    core::Tree tree = make_cap_tree();
    core::compute_fidelity_loss(tree, 2);
    FakeEmbedder emb(2);
    const std::string over_budget =
        "this is an extremely long draft recovered from the identical-request "
        "retry that far exceeds the raw children total of the fixture "
        "this is an extremely long draft recovered from the identical-request "
        "retry that far exceeds the raw children total of the fixture "
        "so it must be hard truncated straight away without any corrective "
        "re-prompt on this path of the knowledge base";
    const std::string expected =
        "this is an extremely long draft recovered from the identical-request "
        "retry that far exceeds the raw children total of the fixture "
        "this is an extremely long draft recovered from the identical-request "
        "retry that far exceeds the raw children total of the fixture "
        "so it must be hard truncated straight away without any";
    FakeLLM llm({maintain::ChatResult{.content = "", .reasoning = ""},
                 maintain::ChatResult{.content = over_budget, .reasoning = ""}});

    const maintain::SummarizeResult res = maintain::summarize_subtree(
        tree, emb, llm,
        maintain::SummarizeOptions{
            .epsilon = 0.0F, .k_anchor = 3, .alpha = 0.5F, .summary_token_cap = kCapTokens},
        0);

    const std::size_t raw_m = core::estimate_tokens(tree.node(1).text) +
                              core::estimate_tokens(tree.node(2).text) +
                              core::estimate_tokens(tree.node(3).text);
    CHECK(core::estimate_tokens(over_budget) > raw_m,
          "fixture sanity: the retried text must exceed the raw children total M", "retry-trunc");
    CHECK(llm.call_count() == 2,
          "a blank first call plus an over-M retry must need exactly two calls", "retry-trunc");
    CHECK(res.truncated, "an over-M retry text must hard-truncate (no third call)", "retry-trunc");
    CHECK(tree.node(0).text == expected,
          "the retry's over-M text must be cut at the last boundary before "
          "4·M + 3 (deterministic)",
          "retry-trunc");
    CHECK(emb.embedded_texts.size() == 1 && emb.embedded_texts[0] == expected,
          "the truncated text must be what gets embedded (S1)", "retry-trunc");
}

void run_e4_blank_reprompt_truncates_first_draft() {
    // First-call content OVER the raw children total M with the (E4) corrective
    // re-prompt coming back fully BLANK (NEW contract): the (M1) fallback must
    // commit the hard-truncated FIRST draft at 4·M + 3 chars (truncated = true)
    // — never an empty commit that silently erases the over-M-but-truncatable
    // draft — with exactly two calls and no throw. The second call being the E4
    // re-prompt (not the blank-content retry) is proven by the correction line
    // in its user message.
    core::Tree tree = make_cap_tree();
    core::compute_fidelity_loss(tree, 2);
    FakeEmbedder emb(2);
    const std::string over_budget =
        "this is an excessively verbose first draft that clearly exceeds the raw "
        "children total by a wide margin "
        "this is an excessively verbose first draft that clearly exceeds the raw "
        "children total by a wide margin "
        "so it clearly needs the corrective re-prompt to bring it down to "
        "size before it can be committed as the parent summary "
        "of this subtree in the knowledge base";
    const std::string expected =
        "this is an excessively verbose first draft that clearly exceeds the raw "
        "children total by a wide margin "
        "this is an excessively verbose first draft that clearly exceeds the raw "
        "children total by a wide margin "
        "so it clearly needs the corrective re-prompt to bring it down to "
        "size before it can be committed as the parent";
    FakeLLM llm({maintain::ChatResult{.content = over_budget, .reasoning = ""},
                 maintain::ChatResult{.content = "", .reasoning = ""}});

    bool threw = false;
    maintain::SummarizeResult res;
    try {
        res = maintain::summarize_subtree(
            tree, emb, llm,
            maintain::SummarizeOptions{
                .epsilon = 0.0F, .k_anchor = 3, .alpha = 0.5F, .summary_token_cap = kCapTokens},
            0);
    } catch (...) {
        threw = true;
    }
    CHECK(!threw, "a blank (E4) re-prompt must NOT throw (no fail-loud)", "e4-blank-fallback");

    const std::size_t raw_m = core::estimate_tokens(tree.node(1).text) +
                              core::estimate_tokens(tree.node(2).text) +
                              core::estimate_tokens(tree.node(3).text);
    CHECK(core::estimate_tokens(over_budget) > raw_m,
          "fixture sanity: the first draft must exceed the raw children total M",
          "e4-blank-fallback");
    CHECK(llm.call_count() == 2,
          "an over-M first draft plus a blank re-prompt must need exactly two calls",
          "e4-blank-fallback");
    const std::vector<maintain::ChatParams> reqs = llm.requests();
    CHECK(reqs.size() == 2, "two recorded requests", "e4-blank-fallback");
    CHECK(contains(reqs[1].messages[1].content, "Rewrite the summary so it is at most"),
          "the second call must be the (E4) corrective re-prompt — it carries the "
          "correction line, which the identical blank-content retry never does",
          "e4-blank-fallback");
    CHECK(res.truncated, "a blank (E4) re-prompt must fall back to hard-truncating the FIRST draft",
          "e4-blank-fallback");
    CHECK(tree.node(0).text == expected,
          "the committed text must be the hard-truncated first draft at 4·M + 3, "
          "not the empty re-prompt",
          "e4-blank-fallback");
    CHECK(emb.embedded_texts.size() == 1 && emb.embedded_texts[0] == expected,
          "the truncated first draft must be what gets embedded (S1)", "e4-blank-fallback");
}

void run_blank_content_with_reasoning_still_retries() {
    // THE corrected-contract pin: reasoning_content is NEVER summary text — not
    // even when it carries a plausible "Draft:" marker. Call 1 returns blank
    // content with a summary-looking draft stranded inside reasoning (the exact
    // shape the pre-fix code harvested); the draft phase must STILL treat the
    // response as blank, retry once with an IDENTICAL request, and commit the
    // second call's CONTENT — thinking must never leak into the tree text or
    // the embedding.
    core::Tree tree = make_cap_tree();
    core::compute_fidelity_loss(tree, 2);
    FakeEmbedder emb(2);
    const std::string reasoning_draft =
        "The quarterly report summarized the team's budget review findings, "
        "projecting higher spending across all departments.";
    const std::string second_content =
        "The quarterly report summarized the team's budget review findings.";
    FakeLLM llm({maintain::ChatResult{
                     .content = "", .reasoning = "We need to summarize. Draft: " + reasoning_draft},
                 maintain::ChatResult{.content = second_content, .reasoning = "whatever"}});

    const maintain::SummarizeResult res =
        maintain::summarize_subtree(tree, emb, llm, kDefaultOpts, 0);

    const std::vector<maintain::ChatParams> reqs = llm.requests();
    CHECK(llm.call_count() == 2,
          "blank content must retry once even when reasoning carries a plausible draft",
          "reasoning-ignored");
    CHECK(messages_identical(reqs[1].messages, reqs[0].messages),
          "the retry must send the SAME messages — no correction line, no bound "
          "to raise",
          "reasoning-ignored");
    CHECK(requests_identical({reqs[0]}, {reqs[1]}),
          "the retry must be an IDENTICAL request (no bound to raise)", "reasoning-ignored");
    CHECK(tree.node(0).text == second_content,
          "the committed text must be the retry's content — never the reasoning draft",
          "reasoning-ignored");
    CHECK(emb.embedded_texts.size() == 1 && emb.embedded_texts[0] == second_content,
          "the embedded text must be the retry's content, not the reasoning draft (S1)",
          "reasoning-ignored");
    CHECK(!res.truncated, "the retried draft fits: no hard truncation", "reasoning-ignored");
}

// -----------------------------------------------------------------------------------
// (15) The budget line states the EFFECTIVE output budget (C1-cap contract): when
// the cap engages below the raw children total M, the user message's REQUIREMENT
// clause must name the cap — the output budget the (E4) machinery actually
// enforces — never the raw M. The "children total ≈ M" clause keeps describing
// the SOURCE size; only the requirement changes. When the cap does not engage
// (output_budget == M) the line is byte-identical to the pre-cap wording (pinned
// by cap-off/cap-ceiling).
// -----------------------------------------------------------------------------------
void run_budget_line_states_effective_budget() {
    // The ship-default cap (100) engages below this fixture's raw Σ (> 100) — the
    // exact upper-tree shape of rebuild #6, where the raw-M user line made the
    // model target M while system rule 5 and (E4) keyed to the cap.
    core::Tree tree = make_over_cap_tree();
    core::compute_fidelity_loss(tree, 2);
    FakeEmbedder emb(2);
    FakeLLM llm({maintain::ChatResult{.content = "concise summary"}});

    (void)maintain::summarize_subtree(tree, emb, llm, kDefaultOpts, 0);

    CHECK(llm.call_count() == 1, "an in-budget draft needs exactly one call", "budget-line");

    const std::size_t raw_m = core::estimate_tokens(tree.node(1).text) +
                              core::estimate_tokens(tree.node(2).text) +
                              core::estimate_tokens(tree.node(3).text);
    CHECK(raw_m > maintain::kDefaultSummaryTokenCap,
          "fixture sanity: the raw children total must exceed the ship-default cap", "budget-line");

    const std::string user = llm.requests()[0].messages[1].content;
    const std::string effective_line = "Budget: children total \u2248 " + std::to_string(raw_m) +
                                       " tokens; your summary must be \u2264 " +
                                       std::to_string(maintain::kDefaultSummaryTokenCap) +
                                       " tokens.";
    CHECK(contains(user, effective_line),
          "the budget line must state the EFFECTIVE budget (min(cap, M)), never raw M",
          "budget-line");
    CHECK(!contains(user, "your summary must be \u2264 " + std::to_string(raw_m) + " tokens."),
          "the requirement clause must never state the raw children total M", "budget-line");
    CHECK(
        contains(llm.requests()[0].messages[0].content,
                 "no more than " + std::to_string(maintain::kDefaultSummaryTokenCap) + " tokens."),
        "system rule 5 and the user budget line must agree on the same output budget",
        "budget-line");
}

// -----------------------------------------------------------------------------------
// (16) Input truncation (ADR-0017 §8): when the children's total tokens exceed
// the LLM context window, the children TEXTS (the inputs) are hard-truncated to
// fit — greedy in child creation order — while the arena is unchanged. M_sent
// (the truncated total) replaces M at every site that keys to it: the budget
// line's context clause reports M_sent, and the (E4) draft-vs-budget
// comparison, correction line, and hard-truncate floor key to M_sent.
// -----------------------------------------------------------------------------------
void run_input_truncation() {
    // (a) Truncation + budget line: a small context window hard-truncates the
    // children texts; the budget line reports M_sent < M_raw; the arena keeps
    // the full child texts.
    {
        core::Tree tree = make_truncation_tree();
        core::compute_fidelity_loss(tree, 2);
        FakeEmbedder emb(2);
        FakeLLM llm({maintain::ChatResult{.content = "concise summary"}}, /*context_window=*/700);

        const maintain::SummarizeResult res =
            maintain::summarize_subtree(tree, emb, llm, kDefaultOpts, 0);

        CHECK(llm.call_count() == 1, "an in-budget draft needs exactly one call", "trunc-a");
        CHECK(!res.truncated, "an in-budget draft is never hard-truncated", "trunc-a");

        const std::size_t m_raw = core::estimate_tokens(tree.node(1).text) +
                                  core::estimate_tokens(tree.node(2).text) +
                                  core::estimate_tokens(tree.node(3).text);
        const std::string user = llm.requests()[0].messages[1].content;
        const std::size_t m_sent = parse_children_total(user);
        CHECK(m_sent > 0 && m_sent < m_raw,
              "the budget line must report M_sent, strictly below the raw M_raw", "trunc-a");
        // Greedy in child order: c1 and c2 (the first two) fit fully; c3 is the
        // boundary child (truncated, full text absent).
        CHECK(contains(user, "Child 1: " + tree.node(1).text),
              "the first child's full text must fit the window", "trunc-a");
        CHECK(contains(user, "Child 2: " + tree.node(2).text),
              "the second child's full text must fit the window", "trunc-a");
        CHECK(contains(user, "Child 3: ") && !contains(user, tree.node(3).text),
              "the boundary child must be truncated (full text absent)", "trunc-a");
        // The arena is unchanged: the stored child texts are still the full ones.
        CHECK(contains(tree.node(1).text, "alpha fact") &&
                  contains(tree.node(2).text, "beta fact") &&
                  contains(tree.node(3).text, "gamma fact"),
              "the arena must keep the full child texts (only the SENT copies are "
              "truncated)",
              "trunc-a");
    }

    // (b) (E4) keys to M_sent: a first draft over M_sent but under M_raw must
    // trigger exactly one corrective re-prompt whose correction line names
    // M_sent — never M_raw. If (E4) keyed to M_raw the draft would be accepted
    // on the first call.
    {
        // Probe run: determine M_sent for this fixture + window.
        core::Tree probe = make_truncation_tree();
        core::compute_fidelity_loss(probe, 2);
        FakeEmbedder probe_emb(2);
        FakeLLM probe_llm({maintain::ChatResult{.content = "ok"}}, /*context_window=*/700);
        (void)maintain::summarize_subtree(probe, probe_emb, probe_llm, kDefaultOpts, 0);
        const std::size_t m_sent =
            parse_children_total(probe_llm.requests()[0].messages[1].content);
        const std::size_t m_raw = core::estimate_tokens(probe.node(1).text) +
                                  core::estimate_tokens(probe.node(2).text) +
                                  core::estimate_tokens(probe.node(3).text);
        CHECK(m_sent > 0 && m_sent < m_raw, "fixture sanity: M_sent < M_raw", "trunc-b");

        // A draft strictly between M_sent and M_raw: over the sent total (so (E4)
        // fires) but under the raw total (so it would NOT fire if (E4) keyed to
        // M_raw).
        const std::size_t draft_tokens = m_sent + (m_raw - m_sent) / 2;
        const std::string first(draft_tokens * 4, 'x');  // estimate_tokens = draft_tokens
        const std::string second = "tight now";
        core::Tree tree = make_truncation_tree();
        core::compute_fidelity_loss(tree, 2);
        FakeEmbedder emb(2);
        FakeLLM llm(
            {maintain::ChatResult{.content = first}, maintain::ChatResult{.content = second}},
            /*context_window=*/700);

        const maintain::SummarizeResult res =
            maintain::summarize_subtree(tree, emb, llm, kDefaultOpts, 0);

        CHECK(core::estimate_tokens(first) > m_sent && core::estimate_tokens(first) < m_raw,
              "fixture sanity: the draft must be over M_sent but under M_raw", "trunc-b");
        CHECK(llm.call_count() == 2,
              "a draft over M_sent (but under M_raw) must trigger exactly one (E4) "
              "re-prompt — proving (E4) keys to M_sent",
              "trunc-b");
        CHECK(tree.node(0).text == second, "the corrected second draft must be committed",
              "trunc-b");
        CHECK(!res.truncated, "the corrected draft fits M_sent: no hard truncation", "trunc-b");
        const std::string correction =
            "Your previous response was " + std::to_string(core::estimate_tokens(first)) +
            " tokens; the limit is " + std::to_string(m_sent) +
            ". Rewrite the summary so it is at most " + std::to_string(m_sent) +
            " tokens, keeping the same coverage.";
        CHECK(contains(llm.requests()[1].messages[1].content, correction),
              "the (E4) correction line must name M_sent — never M_raw", "trunc-b");
    }
}

// -----------------------------------------------------------------------------------
// (17) Input truncation — OMITTED-children path (ADR-0017 §8): when the children
// budget exactly fits the first two children, `remaining` hits 0 after child 2
// and children 3-5 are OMITTED (empty strings pushed) — the boundary-child
// branch never fires. The omitted children's lines are absent from the sent
// content, M_sent is the TRUE sent total (c1+c2, with NO phantom tokens from
// the empty entries — the M1 regression guard), and the arena keeps all five
// full texts (truncation is read-only over the tree).
// -----------------------------------------------------------------------------------
void run_input_truncation_omits_children() {
    core::Tree tree = make_omission_tree();
    core::compute_fidelity_loss(tree, 2);
    FakeEmbedder emb(2);
    // children_budget = context_window - overhead = 534 - 464 = 70 == c1+c2, so
    // remaining hits 0 exactly after child 2 and children 3-5 are omitted.
    FakeLLM llm({maintain::ChatResult{.content = "concise summary"}}, /*context_window=*/534);

    const maintain::SummarizeResult res =
        maintain::summarize_subtree(tree, emb, llm, kDefaultOpts, 0);

    CHECK(llm.call_count() == 1, "an in-budget draft needs exactly one call", "trunc-omit");
    CHECK(!res.truncated, "an in-budget draft is never hard-truncated", "trunc-omit");

    const std::size_t m_sent =
        core::estimate_tokens(tree.node(1).text) + core::estimate_tokens(tree.node(2).text);
    const std::string user = llm.requests()[0].messages[1].content;

    // (a) children 3-5 are OMITTED: no labeled lines, and their full texts never
    // appear in the sent content.
    CHECK(contains(user, "Child 1: " + tree.node(1).text),
          "the first child's full text must fit the window", "trunc-omit");
    CHECK(contains(user, "Child 2: " + tree.node(2).text),
          "the second child's full text must fit the window", "trunc-omit");
    CHECK(!contains(user, "Child 3:") && !contains(user, "Child 4:") && !contains(user, "Child 5:"),
          "children 3-5 must be omitted entirely (no labeled lines)", "trunc-omit");
    CHECK(!contains(user, tree.node(3).text) && !contains(user, tree.node(4).text) &&
              !contains(user, tree.node(5).text),
          "the omitted children's full texts must never appear in the sent content", "trunc-omit");

    // (b) M1 regression guard: the budget line reports M_sent = c1+c2 EXACTLY —
    // no phantom tokens from the omitted (empty) entries.
    CHECK(parse_children_total(user) == m_sent,
          "the budget line must report M_sent = c1+c2 exactly (no phantom tokens)", "trunc-omit");

    // (c) the arena is unchanged: all 5 children keep their full texts.
    CHECK(contains(tree.node(1).text, "alpha fact") && contains(tree.node(2).text, "beta fact") &&
              contains(tree.node(3).text, "gamma fact") &&
              contains(tree.node(4).text, "delta fact") &&
              contains(tree.node(5).text, "epsilon fact"),
          "the arena must keep all 5 full child texts (truncation is read-only)", "trunc-omit");
}

}  // namespace

int main() {
    run_basic_rewrite_reembed_dp();
    run_epsilon_gate();
    run_anchor_walk_alpha_gate();
    run_size_enforcement();
    run_fail_fast();
    run_truncation_determinism();
    run_token_cap_engaged();
    run_token_cap_off_byte_identical();
    run_token_cap_ceiling();
    run_draft_over_m_fires_e4_naming_m();
    run_token_cap_determinism();
    run_draft_subtree_parity();
    run_commit_subtree_scope();
    run_blank_content_retries_identically();
    run_blank_content_twice_commits_empty();
    run_first_call_has_no_max_tokens();
    run_blank_retry_truncates_over_budget();
    run_e4_blank_reprompt_truncates_first_draft();
    run_blank_content_with_reasoning_still_retries();
    run_budget_line_states_effective_budget();
    run_input_truncation();
    run_input_truncation_omits_children();

    if (g_failures == 0) {
        std::printf("setr-maintain-summarize-subtree-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-maintain-summarize-subtree-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
