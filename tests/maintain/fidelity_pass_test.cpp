// fidelity_pass tests (ADR-0021 Decision 7) — the whole-tree faithfulness
// re-summarization leg: the faithfulness gate (faithfulness = round(100*cos)
// in [-100,100], unknown when own_embedding empty or fidelity empty with
// r<1e-6; gate triggers when faithfulness < faithfulness_threshold (default 60)
// or unknown) is exercised for leaf-parent handling, per-node runtime-error
// isolation, and the stale-ancestor case (after a rebuild changes a node's
// children, an ancestor above threshold is re-summarized — the pass gates on
// fresh fidelity from a caller-run compute_fidelity_loss).
//
// Zero-dependency assert harness (mirrors the other maintain tests): CHECK macro
// + main returning failure. A FakeEmbedder (map overrides + deterministic
// FNV-1a-hash-seeded fallback) supplies the re-embed coordinates; a scripted
// FakeLLM with the "!!!THROW!!!" sentinel convention stands in for the Target
// LLM. No store is involved — the pass never persists.

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "setr/core/capability.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/embedding.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/maintain/maintenance_pass.hpp"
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

// -----------------------------------------------------------------------------------
// Test doubles
// -----------------------------------------------------------------------------------

core::Embedding make_emb(std::vector<float> values) {
    core::Embedding e;
    e.values = std::move(values);
    return e;
}

// A dimension-stable embedder for the maintenance path: explicit `overrides` for
// the assertion texts whose coordinates a test controls, otherwise a
// deterministic FNV-1a-hash-seeded vector in [-1, 1) so nothing degenerates to
// all-zeros (which would flatten every similarity comparison).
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
// per-node error-isolation surface.
class FakeLLM : public maintain::TargetLLM {
  public:
    explicit FakeLLM(std::vector<std::string> script) : script_(std::move(script)) {}

    maintain::ChatResult complete(const maintain::ChatParams &) const override {
        std::lock_guard<std::mutex> lock(requests_mutex_);
        const std::size_t i = call_count_++;
        if (i < script_.size() && script_[i] == kThrowSentinel) {
            throw std::runtime_error("simulated transport failure");
        }
        maintain::ChatResult result;
        result.content = (i < script_.size()) ? script_[i] : std::string("ok");
        return result;
    }

    std::size_t call_count() const { return call_count_.load(); }

  private:
    std::vector<std::string> script_;
    mutable std::atomic<std::size_t> call_count_{0};
    mutable std::mutex requests_mutex_;
};

// -----------------------------------------------------------------------------------
// Test fixtures
// -----------------------------------------------------------------------------------

// The gating arena — a 3-level tree with exactly three internal nodes (A's leaves
// are added before B, so B lands at arena id 4):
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

// The leaf-parent arena — two pure leaf-parents, one drifted and one not:
//   root(0, {0,0}) -> P(1, {1,0}) -> L1(2, {0,0}), L2(3, {0,0})   [P drifted]
//                     B(4, {0.5,0.5}) -> L3(5, {0,1}), L4(6, {1,0}) [B not drifted]
// After the DP (spherical recurrence, ADR-0003 §2–§4): P fidelity {-1,0} (norm
// 1.0; children mean {0,0} → m̂ = 0), B fidelity {0.2071,0.2071} (norm 0.2929;
// m(B) = {0.5,0.5} → m̂ = {0.7071,0.7071}), root fidelity {0.7071,0.7071} (norm
// 1.0; m(root) = mean({0,0},{0.7071,0.7071}) = {0.3536,0.3536} → m̂ =
// {0.7071,0.7071}).
core::Tree make_leaf_parent_tree() {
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
    l1.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(l1));
    core::Node l2;
    l2.text = "L2 fact";
    l2.is_leaf = true;
    l2.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(l2));

    core::Node b;
    b.text = "B";
    b.is_leaf = false;
    b.own_embedding = make_emb({0.5F, 0.5F});
    t.add_node(std::move(b));
    core::Node l3;
    l3.text = "L3 fact";
    l3.is_leaf = true;
    l3.own_embedding = make_emb({0.0F, 1.0F});
    t.add_node(std::move(l3));
    core::Node l4;
    l4.text = "L4 fact";
    l4.is_leaf = true;
    l4.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(l4));

    t.node(0).child_ids = {1, 4};
    t.node(1).child_ids = {2, 3};
    t.node(4).child_ids = {5, 6};
    t.set_root(0);
    return t;
}

// The stale-ancestor arena — the POST-rebuild shape: root(0, {1,0}) ->
// P(1, {0,0}) -> L1(2), L2(3), L3(4) (all {0,0}). P's children changed (a rebuild
// spliced L3 in), so root's summary is stale: after compute_fidelity_loss root's
// fidelity is {-1,0} (norm 1.0) while P's is {0,0} (norm 0).
core::Tree make_stale_ancestor_tree() {
    core::Tree t;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(root));

    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.0F, 0.0F});
    t.add_node(std::move(p));

    for (int i = 0; i < 3; ++i) {
        core::Node leaf;
        leaf.text = "L" + std::to_string(i + 1) + " fact";
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({0.0F, 0.0F});
        t.add_node(std::move(leaf));
    }

    t.node(0).child_ids = {1};
    t.node(1).child_ids = {2, 3, 4};
    t.set_root(0);
    return t;
}

// -----------------------------------------------------------------------------------
// G1 — faithfulness gating: a node with faithfulness < threshold (or unknown
// r<1e-6/empty) is re-summarized; a faithful node (round(100*cos) >=60) is not.
// -----------------------------------------------------------------------------------

void run_fidelity_leg_gating() {
    core::Tree tree = make_three_level_tree();
    core::compute_fidelity_loss(tree, 2);
    // Hand-set A faithful and B unfaithful (DP would overwrite, so set AFTER DP).
    // A: own {-1,0} + fidelity {0.1,0} => centroid {-0.9,0}, faith 100 (faithful,
    // below gate). B: own {1,0} + fidelity {-1,0} => centroid {0,0}, r=0
    // unknown => gate triggers (faithfulness unknown). A visited first in
    // post-order, so its hand-set value is what the gate reads.
    tree.node(1).fidelity = {0.1F, 0.0F};                  // A: faith 100 (faithful)
    tree.node(4).fidelity = {-1.0F, 0.0F};                 // B: unknown (r<1e-6) => triggers
    tree.node(0).own_embedding = make_emb({-1.0F, 1.0F});  // root faithful both before/after
    FakeEmbedder emb(2);
    emb.overrides["draftB"] = {0.0F, 0.0F};
    FakeLLM llm({"draftB"});
    const core::Calibration cal{1.0F, 1.0F};
    maintain::MaintainOptions opts{.faithfulness_threshold = 60};

    const std::size_t count = maintain::re_summarize_faithfulness_pass(tree, emb, llm, opts, cal);

    CHECK(count == 1, "only B (faith <60 or unknown) is re-summarized", "gate");
    CHECK(llm.call_count() == 1, "exactly one summarize call", "gate");
    CHECK(tree.node(4).text == "draftB", "B's summary must be the accepted draft", "gate");
    CHECK(tree.node(1).text == "A", "A (faithful) must be untouched", "gate");
}

// -----------------------------------------------------------------------------------
// G2 — leaf-parent handling: a leaf-parent qualifies only when genuinely drifted.
// -----------------------------------------------------------------------------------
void run_leaf_parent_handling() {
    core::Tree tree = make_leaf_parent_tree();
    core::compute_fidelity_loss(tree, 2);
    tree.node(0).own_embedding =
        make_emb({1.0F, 1.0F});  // root faithful (centroid {0.7071,0.7071})
    FakeEmbedder emb(2);
    emb.overrides["draftP"] = {0.0F, 0.0F};
    FakeLLM llm({"draftP"});
    const core::Calibration cal{1.0F, 1.0F};
    maintain::MaintainOptions opts{.faithfulness_threshold = 60};

    const std::size_t count = maintain::re_summarize_faithfulness_pass(tree, emb, llm, opts, cal);

    CHECK(count == 1, "only the drifted leaf-parent P (faith unknown) is re-summarized", "leaf");
    CHECK(llm.call_count() == 1, "exactly one summarize call", "leaf");
    CHECK(tree.node(1).text == "draftP", "P's summary must be the accepted draft", "leaf");
    CHECK(tree.node(4).text == "B", "the non-drifted leaf-parent B must be untouched", "leaf");
    CHECK(tree.node(2).is_leaf && tree.node(3).is_leaf,
          "leaves are never re-summarized (empty fidelity -> norm 0)", "leaf");
}
// G3 — per-node error isolation: a throwing LLM on one node does not abort the
void run_per_node_error_isolation() {
    core::Tree tree = make_three_level_tree();
    core::compute_fidelity_loss(tree, 2);
    // Both A and B trigger the faithfulness gate (unknown r<1e-6); A's summarize
    // throws (isolated), B's succeeds. Post-order visits A before B.
    tree.node(1).fidelity = {1.0F, 0.0F};                  // A: own {-1,0}+{1,0}=>{0,0} unknown
    tree.node(4).fidelity = {-1.0F, 0.0F};                 // B: own {1,0}+{-1,0}=>{0,0} unknown
    tree.node(0).own_embedding = make_emb({-1.0F, 1.0F});  // root faithful
    FakeEmbedder emb(2);
    emb.overrides["draftB"] = {0.0F, 0.0F};
    FakeLLM llm({"!!!THROW!!!", "draftB"});
    const core::Calibration cal{1.0F, 1.0F};
    maintain::MaintainOptions opts{.faithfulness_threshold = 60};

    const std::size_t count = maintain::re_summarize_faithfulness_pass(tree, emb, llm, opts, cal);

    CHECK(count == 1, "the throwing node is isolated (not counted); B succeeds", "iso");
    CHECK(llm.call_count() == 2, "the throw counts as a call; B's draft is the second", "iso");
    CHECK(tree.node(1).text == "A", "the erroring node must be untouched (retried next pass)",
          "iso");
    CHECK(tree.node(4).text == "draftB", "the non-erroring node must be re-summarized", "iso");
}
// -----------------------------------------------------------------------------------

void run_stale_ancestor() {
    core::Tree tree = make_stale_ancestor_tree();
    // The caller (Phase 4) runs the whole-tree DP BEFORE the pass: the pass gates
    // on FRESH fidelity. Without this, root's stored fidelity is empty (faith 100)
    // and the stale ancestor would be skipped.
    core::compute_fidelity_loss(tree, 2);
    // P was built with own {0,0} (zero) which is always unknown; make it faithful
    // with a non-zero own and small fidelity so it is not re-summarized, while
    // keeping fidelity size == d_emb to satisfy summarize_draft's child check
    // when root is re-summarized (root's child P is non-leaf).
    tree.node(1).own_embedding = make_emb({1.0F, 0.0F});
    tree.node(1).fidelity = {0.1F, 0.0F};  // faith 100, faithful
    FakeEmbedder emb(2);
    // The root has ONE child (P), so M_sent = 1 token: the draft must be a single
    // token to be accepted on the first call (a longer draft would trigger the
    // correction line and a second call).
    emb.overrides["sum"] = {0.0F, 0.0F};
    FakeLLM llm({"sum"});
    const core::Calibration cal{1.0F, 1.0F};
    maintain::MaintainOptions opts{.faithfulness_threshold = 60};

    const std::size_t count = maintain::re_summarize_faithfulness_pass(tree, emb, llm, opts, cal);

    CHECK(count == 1, "the stale ancestor (root) with faith unknown is re-summarized", "stale");
    CHECK(llm.call_count() == 1, "exactly one summarize call", "stale");
    CHECK(tree.node(0).text == "sum", "the root's stale summary must be rewritten", "stale");
    CHECK(tree.node(1).text == "P", "P (faith 100) must be untouched", "stale");
}

// -----------------------------------------------------------------------------------
// G5 — empty tree: nothing to re-summarize, no LLM call.
// -----------------------------------------------------------------------------------

void run_empty_tree() {
    core::Tree tree;
    FakeEmbedder emb(2);
    FakeLLM llm({});
    const core::Calibration cal;
    const std::size_t count =
        maintain::re_summarize_faithfulness_pass(tree, emb, llm, maintain::MaintainOptions{}, cal);
    CHECK(count == 0, "an empty tree re-summarizes nothing", "empty");
    CHECK(llm.call_count() == 0, "an empty tree never calls the LLM", "empty");
}

// Empty-node Phase 3: empty parent (text="", own_embedding drifted from children's
// mean) must be re-summarized via faithfulness gate (unknown r<1e-6). Children's
// mean is {0,0}, own at {10,0} => fidelity {-10,0}, centroid {0,0}, r=0 unknown.
void run_empty_node_phase3() {
    core::Tree tree;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({10.0F, 0.0F});
    tree.add_node(std::move(root));
    core::Node empty_parent;
    empty_parent.text = "";
    empty_parent.is_leaf = false;
    // own_embedding = mean of children would be {0,0} but we set drifted to trigger gate
    empty_parent.own_embedding = make_emb({10.0F, 0.0F});
    empty_parent.subtree_depth = 1;
    tree.add_node(std::move(empty_parent));
    for (int i = 0; i < 2; ++i) {
        core::Node leaf;
        leaf.text = "leaf" + std::to_string(i) + " fact";
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({0.0F, 0.0F});
        leaf.subtree_depth = 0;
        core::NodeId id = tree.add_node(std::move(leaf));
        tree.node(1).child_ids.push_back(id);
    }
    tree.node(0).child_ids = {1};
    tree.set_root(0);
    // Pre-pass invariants: empty node has text=="" (empty) and drifted embedding.
    CHECK(tree.node(1).text == "", "empty parent initially text empty", "empty-phase3-pre");
    {
        const auto &ev = tree.node(1).own_embedding.values;
        CHECK(ev.size() == 2 && ev[0] == 10.0F && ev[1] == 0.0F, "empty parent drifted embedding",
              "empty-phase3-pre");
        // Children's mean is {0,0} — verify drift vs mean.
        CHECK(ev[0] != 0.0F || ev[1] != 0.0F, "empty parent embedding != mean(children)",
              "empty-phase3-pre");
    }
    core::compute_fidelity_loss(tree, 2);
    core::compute_subtree_depths(tree);
    // After DP, empty_parent fidelity = {-10,0}, centroid {0,0} norm 0 => unknown => gate triggers
    FakeEmbedder emb(2);
    emb.overrides["summarized"] = {0.0F, 0.0F};
    FakeLLM llm({"summarized"});
    core::Calibration cal{1.0F, 1.0F};
    maintain::MaintainOptions opts;
    opts.faithfulness_threshold = 60;
    const std::size_t count = maintain::re_summarize_faithfulness_pass(tree, emb, llm, opts, cal);
    CHECK(count >= 1, "empty parent must be re-summarized", "empty-phase3");
    CHECK(llm.call_count() >= 1, "empty parent triggered at least one LLM call",
          "empty-phase3-llm");
    CHECK(tree.node(1).text == "summarized", "empty parent text filled after Phase 3",
          "empty-phase3b");
    CHECK(!tree.node(1).own_embedding.values.empty(), "empty parent embedding filled",
          "empty-phase3-emb");
}

}  // namespace

int main() {
    run_fidelity_leg_gating();
    run_leaf_parent_handling();
    run_per_node_error_isolation();
    run_stale_ancestor();
    run_empty_tree();
    run_empty_node_phase3();

    if (g_failures == 0) {
        std::printf("setr-maintain-fidelity-pass-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-maintain-fidelity-pass-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
