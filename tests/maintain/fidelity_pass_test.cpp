// fidelity_pass tests (ADR-0021 Decision 7) — the whole-tree faithfulness
// re-summarization leg. Its trigger is structural completeness (empty text or
// unset own_embedding) plus, while MaintainOptions::faithfulness_gate_enabled is
// set, the faithfulness gate (faithfulness = round(100*cos) in [-100,100],
// unknown when own_embedding empty or fidelity empty with r<1e-6; triggers when
// faithfulness < faithfulness_threshold (default 60) or unknown). The gate cases
// — leaf-parent handling, per-node runtime-error isolation, the level-end-DP
// case, and the stale-ancestor case (after a rebuild changes a node's children,
// an ancestor above threshold is re-summarized — the pass gates on fresh fidelity
// from a caller-run compute_fidelity_loss) — opt the gate in explicitly;
// run_gate_disabled_completeness_only covers the shipped default, where only
// structurally incomplete nodes are drafted.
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
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "harness.hpp"
#include "setr/core/capability.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/embedding.hpp"
#include "setr/core/faithfulness.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/maintain/maintenance_pass.hpp"
#include "setr/maintain/target_llm.hpp"

namespace core = setr::core;
namespace maintain = setr::maintain;

namespace {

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
    opts.faithfulness_gate_enabled = true;

    const std::size_t count = maintain::re_summarize_faithfulness_pass(tree, emb, llm, opts, cal);

    CHECK(count == 1, "only B (faith <60 or unknown) is re-summarized", "gate");
    CHECK(llm.call_count() == 1, "exactly one summarize call", "gate");
    CHECK(tree.node(4).text == "draftB", "B's summary must be the accepted draft", "gate");
    CHECK(tree.node(1).text == "A", "A (faithful) must be untouched", "gate");
}

// -----------------------------------------------------------------------------------
// G1b — the shipped default: faithfulness_gate_enabled is false. Only structurally
// incomplete nodes are drafted. G carries non-empty text with a zero centroid (own
// {1,0} + fidelity {-1,0}, r<1e-6) — exactly the node the enabled gate would
// re-summarize — while E is an Empty rebuild node (text="", own_embedding = the
// children's mean, so its faithfulness is a healthy 100). Both must live at the
// same depth so the difference is the gate alone, not the level walk.
// -----------------------------------------------------------------------------------
void run_gate_disabled_completeness_only() {
    //   root(0) -> G(1) -> g1(2), g2(3)   [G: text "G", degraded faithfulness]
    //              E(4) -> e1(5), e2(6)   [E: text "", the rebuild's Empty node]
    core::Tree tree;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.0F, 0.0F});
    tree.add_node(std::move(root));

    core::Node g;
    g.text = "G";
    g.is_leaf = false;
    g.own_embedding = make_emb({1.0F, 0.0F});
    tree.add_node(std::move(g));
    core::Node g1;
    g1.text = "g1 fact";
    g1.is_leaf = true;
    g1.own_embedding = make_emb({0.0F, 0.0F});
    tree.add_node(std::move(g1));
    core::Node g2;
    g2.text = "g2 fact";
    g2.is_leaf = true;
    g2.own_embedding = make_emb({0.0F, 0.0F});
    tree.add_node(std::move(g2));

    core::Node e;
    e.text = "";
    e.is_leaf = false;
    e.own_embedding = make_emb({0.5F, 0.5F});  // the rebuild's birth mean of e1/e2
    tree.add_node(std::move(e));
    core::Node e1;
    e1.text = "e1 fact";
    e1.is_leaf = true;
    e1.own_embedding = make_emb({0.0F, 1.0F});
    tree.add_node(std::move(e1));
    core::Node e2;
    e2.text = "e2 fact";
    e2.is_leaf = true;
    e2.own_embedding = make_emb({1.0F, 0.0F});
    tree.add_node(std::move(e2));

    tree.node(0).child_ids = {1, 4};
    tree.node(1).child_ids = {2, 3};
    tree.node(4).child_ids = {5, 6};
    tree.set_root(0);
    core::compute_fidelity_loss(tree, 2);
    // Hand-set AFTER the DP (the DP would overwrite it): G's centroid becomes own
    // {1,0} + fidelity {-1,0} = {0,0}, r<1e-6. Asserted BEFORE the pass, because
    // the level-end DP rewrites G's fidelity once E commits.
    tree.node(1).fidelity = {-1.0F, 0.0F};
    CHECK(
        !core::compute_faithfulness(tree.node(1).own_embedding, tree.node(1).fidelity).has_value(),
        "G's faithfulness is unknown: the ENABLED gate would re-summarize it", "bypass-pre");

    FakeEmbedder emb(2);
    emb.overrides["filled"] = {0.5F, 0.5F};
    FakeLLM llm({"filled"});
    const core::Calibration cal{1.0F, 1.0F};
    // DEFAULTS: the gate is off; faithfulness_threshold stays at its 60 ship value.
    maintain::MaintainOptions opts;

    const std::size_t count = maintain::re_summarize_faithfulness_pass(tree, emb, llm, opts, cal);

    CHECK(count == 1, "gate disabled: only the structurally incomplete node is drafted", "bypass");
    CHECK(llm.call_count() == 1, "gate disabled: exactly one LLM call, none for G", "bypass-llm");
    CHECK(tree.node(4).text == "filled", "the Empty node's text becomes the scripted draft",
          "bypass-empty");
    CHECK(tree.node(1).text == "G", "G (non-empty text, degraded faithfulness) stays untouched",
          "bypass-g");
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
    opts.faithfulness_gate_enabled = true;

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
    // A and B both trip the gate at the SAME depth, so the default 0 = auto would
    // draft them concurrently and race the throw sentinel onto either node — the
    // per-node text assertions below would flake. Pin 1 (sequential) to keep the
    // deterministic post-order A-before-B draft order the assertions rely on.
    maintain::MaintainOptions opts{.faithfulness_threshold = 60};
    opts.faithfulness_gate_enabled = true;
    opts.max_concurrency = 1;

    const std::size_t count = maintain::re_summarize_faithfulness_pass(tree, emb, llm, opts, cal);

    CHECK(count == 1, "the throwing node is isolated (not counted); B succeeds", "iso");
    CHECK(llm.call_count() == 2, "the throw counts as a call; B's draft is the second", "iso");
    CHECK(tree.node(1).text == "A", "the erroring node must be untouched (retried next pass)",
          "iso");
    CHECK(tree.node(4).text == "draftB", "the non-erroring node must be re-summarized", "iso");
}
// -----------------------------------------------------------------------------------
// G3b — a parent whose children ALL have empty text: the SENT children total
// M_sent is 0 (only non-empty child texts are sent to the model), so
// summarize_draft refuses the draft with std::runtime_error instead of asking for
// a "≤ 0 tokens" summary and committing a hard-truncated fragment. The pass
// isolates the refusal exactly like an LLM failure: the node is left Empty
// (retried next pass) and the error is counted. No LLM call happens.
// -----------------------------------------------------------------------------------
void run_no_content_children_isolated() {
    core::Tree tree;
    core::Node parent;
    parent.text = "";  // Empty node: the pass always drafts an empty-text node
    parent.is_leaf = false;
    parent.own_embedding = make_emb({0.5F, 0.5F});
    parent.subtree_depth = 1;
    tree.add_node(std::move(parent));
    for (int i = 0; i < 2; ++i) {
        core::Node leaf;
        leaf.text = "";  // nothing to send: M_sent stays 0
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({1.0F, 0.0F});
        leaf.subtree_depth = 0;
        const core::NodeId id = tree.add_node(std::move(leaf));
        tree.node(0).child_ids.push_back(id);
    }
    tree.set_root(0);
    core::compute_fidelity_loss(tree, 2);

    FakeEmbedder emb(2);
    FakeLLM llm({"would-be summary"});
    const core::Calibration cal{1.0F, 1.0F};
    maintain::MaintainOptions opts{.faithfulness_threshold = 60};

    std::size_t errors = 0;
    const std::size_t count =
        maintain::re_summarize_faithfulness_pass(tree, emb, llm, opts, cal, errors);

    CHECK(count == 0, "no node is re-summarized when every child text is empty", "no-content");
    CHECK(errors == 1, "the refused draft is counted as an isolated error", "no-content-err");
    CHECK(tree.node(0).text.empty(), "the node stays Empty (retried on the next pass)",
          "no-content-text");
    CHECK(llm.call_count() == 0, "the refusal happens before any LLM call", "no-content-llm");
}

// -----------------------------------------------------------------------------------
// G3c — the pass leaves a CANONICAL whole-tree DP behind. Commits use the deferred
// DP scope and ONE whole-tree DP runs after each level's commit loop, so after the
// pass every stored fidelity/loss must equal a freshly recomputed whole-tree DP —
// including a level where some commits threw (the isolation is per node, not per
// level). Omitting the level-end DP (or running it before the commits) leaves the
// ancestors of a committed node stale and fails this check.
// -----------------------------------------------------------------------------------
void run_level_dp_canonical_after_pass() {
    core::Tree tree = make_three_level_tree();
    core::compute_fidelity_loss(tree, 2);
    // A (id 1) and B (id 4) both trip the gate (centroid r<1e-6 => unknown); A's
    // summarize throws (isolated), B's succeeds. Both are at the same depth, so
    // they commit in the same level — the level whose end must still run the DP.
    tree.node(1).fidelity = {1.0F, 0.0F};
    tree.node(4).fidelity = {-1.0F, 0.0F};
    tree.node(0).own_embedding = make_emb({-1.0F, 1.0F});
    FakeEmbedder emb(2);
    emb.overrides["draftB"] = {0.0F, 0.0F};
    FakeLLM llm({"!!!THROW!!!", "draftB"});
    const core::Calibration cal{1.0F, 1.0F};
    maintain::MaintainOptions opts{.faithfulness_threshold = 60};
    opts.faithfulness_gate_enabled = true;
    opts.max_concurrency = 1;

    const std::size_t count = maintain::re_summarize_faithfulness_pass(tree, emb, llm, opts, cal);
    CHECK(count == 1, "one node re-summarized, the throwing one isolated", "dp-canonical");

    core::Tree canonical = tree;
    core::compute_fidelity_loss(canonical, 2);
    bool identical = true;
    for (std::size_t id = 0; id < tree.size(); ++id) {
        if (tree.node(id).fidelity != canonical.node(id).fidelity ||
            tree.node(id).loss != canonical.node(id).loss) {
            identical = false;
        }
    }
    CHECK(identical, "the pass must leave a canonical whole-tree DP behind (level-end DP ran)",
          "dp-canonical-fresh");
}

// -----------------------------------------------------------------------------------
// G3d — the pass refuses a tree whose DP preconditions do not hold BEFORE writing
//     anything. `compute_fidelity_loss` runs at the end of each level, i.e. AFTER
//     that level's commits, so a tree it would reject must be rejected up front;
//     otherwise the pass aborts with the arena already rewritten and nothing
//     persisted (run_maintenance_pass saves only on a normal return), breaking the
//     mutate-then-persist pair.
// -----------------------------------------------------------------------------------
void run_dp_preconditions_checked_before_mutation() {
    core::Tree tree = make_three_level_tree();
    // A (id 1) keeps an UNSET own_embedding — dp_walk rejects it — and its leaves
    // carry no text, so A's own draft fails (the all-Empty guard) and A stays
    // untouched. B (id 4) is a normal gated candidate at the SAME depth whose
    // draft succeeds, so pre-fix the level committed B and only then reached the
    // level-end DP, which threw over A: the arena was written with nothing
    // persisted (run_maintenance_pass saves only on a normal return).
    tree.node(1).own_embedding = core::Embedding{};
    tree.node(2).text.clear();
    tree.node(3).text.clear();
    tree.node(4).fidelity = {-1.0F, 0.0F};

    std::vector<std::string> texts_before;
    texts_before.reserve(tree.size());
    for (std::size_t id = 0; id < tree.size(); ++id) {
        texts_before.push_back(tree.node(id).text);
    }

    FakeEmbedder emb(2);
    emb.overrides["draftB"] = {0.0F, 0.0F};
    FakeLLM llm({"draftB"});
    const core::Calibration cal{1.0F, 1.0F};
    maintain::MaintainOptions opts{.faithfulness_threshold = 60};
    // B is the gated candidate whose commit would land before a missing
    // up-front DP check — the scenario the "no partial mutation" assertion
    // depends on, so the gate stays on here.
    opts.faithfulness_gate_enabled = true;
    opts.max_concurrency = 1;

    bool threw_logic = false;
    try {
        (void)maintain::re_summarize_faithfulness_pass(tree, emb, llm, opts, cal);
    } catch (const std::logic_error &) {
        threw_logic = true;
    }
    CHECK(threw_logic, "a tree the level-end DP would reject must fail as logic_error", "dp-pre");
    bool unchanged = true;
    for (std::size_t id = 0; id < tree.size(); ++id) {
        if (tree.node(id).text != texts_before[id]) {
            unchanged = false;
        }
    }
    CHECK(unchanged, "the refusal must happen BEFORE the first commit (no partial mutation)",
          "dp-pre-unchanged");
    CHECK(llm.call_count() == 0, "no draft may be requested for a tree the DP will reject",
          "dp-pre-llm");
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
    opts.faithfulness_gate_enabled = true;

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

// Empty-node Phase 3: the rebuild's Empty parent (text="") must be filled by this
// pass — the structural-completeness trigger does that under the shipped default
// (gate disabled) and keeps doing it with the gate enabled. The own_embedding is
// deliberately drifted from the children's mean {0,0} (a real birth mean would
// equal it), so with the gate enabled the node's centroid would be {0,0}
// (r=0) and it would additionally qualify as faithfulness-unknown.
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
    // own_embedding deliberately drifted from the children's mean (which is {0,0})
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
    // After DP, empty_parent fidelity = {-10,0}; the empty text is what qualifies
    // it here (its centroid is {0,0}, r=0, the gate-enabled unknown case).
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
    run_gate_disabled_completeness_only();
    run_leaf_parent_handling();
    run_per_node_error_isolation();
    run_no_content_children_isolated();
    run_level_dp_canonical_after_pass();
    run_dp_preconditions_checked_before_mutation();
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
