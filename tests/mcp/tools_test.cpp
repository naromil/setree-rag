// v0 MCP tool-surface tests (slice B4) — the register_default_tools seam.
//
// Zero-dependency assert harness (mirrors tests/maintain/maintenance_pass_test.cpp):
// CHECK macro + main returning failure. The app's seam source
// (mcp_server_tools.cpp) is compiled directly into this test (see
// tests/mcp/CMakeLists.txt for the deliberate deviation rationale) and driven
// through FULL JSON-RPC round-trips against McpServer::handle_line.
//
// Test doubles: a zero-vector FakeEmbedder (tests/core/main.cpp TestEmbedder
// pattern — dim()=kDim, embed() returns the zero vector, which Embedding::normalize
// leaves unchanged), a scripted FakeLLM (tests/maintain doubles pattern —
// complete() returns canned ChatResult entries), and a REAL SqliteTreeStore against
// a unique temp file (tests/store pattern) so the trigger_maintain persistence and
// baseline-reload assertions exercise genuine on-disk state.
//
// The tree fixture is the maintain-test G6 skewed arena (DP-consistent, depths
// computed, saved to the store):
//   P(0, {0.5,0.5}) -> C1(1, {5.5,0.5}) -> L1(2, {1,0}), L2(3, {0,1})
//                      C2(4, {0.5,0.5}) -> D(5, {0.5,0.5}) -> L3(6, {1,0}), L4(7, {0,1})
// Internal losses {C1: 5.0, C2: 0.0, D: 0.0, P: 2.5}, norms {5.0, 0, 0, 0}.
//
// With the zero-vector prompt embedding and calib {beta=1, tau=0.5, baselines 1.0}:
// capability(P)=2.5 and capability(C1)=5.0 are >= tau (not capable -> descend),
// capability(C2)=0 < tau (capable -> select, halt) — so the default-budget cut is
// {L1, L2, C2}, and a budget-2 call (which cannot hold L1+L2+C2 at 3 tokens)
// collapses the root frame to {P}.

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <unistd.h>

#include "mcp_server_tools.hpp"
#include "tree_rag/core/capability.hpp"
#include "tree_rag/core/embedder.hpp"
#include "tree_rag/core/fidelity.hpp"
#include "tree_rag/core/tree.hpp"
#include "tree_rag/core/tree_node.hpp"
#include "tree_rag/mcp/mcp_server.hpp"
#include "tree_rag/maintain/target_llm.hpp"
#include "tree_rag/store/sqlite_tree_store.hpp"

namespace core = tree_rag::core;
namespace maintain = tree_rag::maintain;
namespace mcp = tree_rag::mcp;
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

constexpr double kTol = 1e-4;
constexpr std::size_t kDim = 2;

bool floats_close(float a, float b) {
    return std::fabs(static_cast<double>(a) - static_cast<double>(b)) <= kTol;
}

// -----------------------------------------------------------------------------------
// Test doubles
// -----------------------------------------------------------------------------------

core::Embedding make_emb(std::vector<float> values) {
    core::Embedding e;
    e.values = std::move(values);
    return e;
}

// The tests/core/main.cpp TestEmbedder pattern: ambient dim kDim, every embed a
// zero vector (Embedding::normalize leaves the zero prompt embedding unchanged).
struct FakeEmbedder : core::Embedder {
    std::size_t dim() const override { return kDim; }
    std::vector<float> embed(std::string_view) const override {
        return std::vector<float>(kDim, 0.0F);
    }
};

// A scripted TargetLLM: call i returns script[i]; a call past the end of the script
// degrades to the short default draft "ok". Every request is captured so tests can
// assert prompt content (the ε-gate discriminator test reads the anchor block from
// the user message).
class FakeLLM : public maintain::TargetLLM {
   public:
    explicit FakeLLM(std::vector<std::string> script) : script_(std::move(script)) {}

    maintain::ChatResult complete(const maintain::ChatParams& params) const override {
        requests_.push_back(params);
        const std::size_t i = call_count_++;
        maintain::ChatResult result;
        result.content = (i < script_.size()) ? script_[i] : std::string("ok");
        return result;
    }

    std::size_t call_count() const { return call_count_; }
    const std::vector<maintain::ChatParams>& requests() const { return requests_; }

   private:
    std::vector<std::string> script_;
    mutable std::size_t call_count_{0};
    mutable std::vector<maintain::ChatParams> requests_;
};

// A unique temp db path under the system temp dir; removed on destruction (mirrors
// tests/store/sqlite_tree_store_test.cpp).
struct TempDb {
    std::filesystem::path path;
    TempDb() {
        const std::string name =
            "tree_rag_mcp_tools_test_" +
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

// -----------------------------------------------------------------------------------
// Fixture: skewed tree + temp-file store + fake doubles + registered default tools
// -----------------------------------------------------------------------------------

// The G6 skewed arena (see file header for the shape).
void build_skewed_tree(core::Tree& t) {
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.5F, 0.5F});
    t.add_node(std::move(p));  // id 0

    core::Node c1;
    c1.text = "C1";
    c1.is_leaf = false;
    c1.own_embedding = make_emb({5.5F, 0.5F});
    t.add_node(std::move(c1));  // id 1
    core::Node l1;
    l1.text = "L1 fact";
    l1.is_leaf = true;
    l1.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(l1));  // id 2
    core::Node l2;
    l2.text = "L2 fact";
    l2.is_leaf = true;
    l2.own_embedding = make_emb({0.0F, 1.0F});
    t.add_node(std::move(l2));  // id 3

    core::Node c2;
    c2.text = "C2";
    c2.is_leaf = false;
    c2.own_embedding = make_emb({0.5F, 0.5F});
    t.add_node(std::move(c2));  // id 4
    core::Node d;
    d.text = "D";
    d.is_leaf = false;
    d.own_embedding = make_emb({0.5F, 0.5F});
    t.add_node(std::move(d));  // id 5
    core::Node l3;
    l3.text = "L3 fact";
    l3.is_leaf = true;
    l3.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(l3));  // id 6
    core::Node l4;
    l4.text = "L4 fact";
    l4.is_leaf = true;
    l4.own_embedding = make_emb({0.0F, 1.0F});
    t.add_node(std::move(l4));  // id 7

    t.node(0).child_ids = {1, 4};
    t.node(1).child_ids = {2, 3};
    t.node(4).child_ids = {5};
    t.node(5).child_ids = {6, 7};
    t.set_root(0);
}

// The G6 skewed arena (see file header for the shape).
struct ServerFixture {
    TempDb db;
    store::SqliteTreeStore store;
    core::Tree tree;
    FakeEmbedder embedder;
    core::Calibration calib;
    std::optional<FakeLLM> llm;
    std::optional<std::reference_wrapper<const maintain::TargetLLM>> llm_ref;
    mcp::McpServer server;

    // `cal` is the calibration the server serves with; `script` scripts the FakeLLM
    // when the LLM is engaged; `alpha_1` is the ε ratio passed to
    // register_default_tools (slice B6 — ε = α₁ · fidelity_baseline).
    ServerFixture(const core::Calibration& cal, std::size_t default_budget,
                  bool engage_llm, std::vector<std::string> script,
                  float alpha_1 = 1.0F)
        : store(db.path), calib(cal),
          server(mcp::McpServerInfo{"tree-rag-mcp-tools-test", "0.0.0"}) {
        build_skewed_tree(tree);
        core::compute_fidelity_loss(tree, kDim);
        core::compute_subtree_depths(tree);
        store.save_tree(tree);  // the app loads the tree from the store

        if (engage_llm) {
            llm.emplace(std::move(script));
            llm_ref.emplace(*llm);
        }
        tree_rag::app::register_default_tools(server, tree, embedder, store, llm_ref,
                                              calib, default_budget, alpha_1);
    }
};

// The ε-gate arena (slice B6) — the ONLY arena that exercises the summarizer's ε
// gate through trigger_maintain (the G6 arena cannot: its summarize calls are C1's
// RC2 drafts whose children are leaves ‖fid‖ = 0, and C1's ‖fid‖ = 5.0 only matters
// when C1 is a child of a summarized node, which never happens in G6):
//   P(0, loss 15, ‖fid‖ 0) -> A(1, ‖fid‖ 5.0) -> L1(2), L2(3)
//                            B(4, ‖fid‖ 5.0) -> L3(5), L4(6)
//
// Fidelity/loss is HAND-SET (the make_epsilon_tree pattern — never
// compute_fidelity_loss first, it would overwrite); the arena stays DP-valid
// (every internal has children, every own_embedding set, depths computed) so the
// pass's final whole-tree recompute succeeds.
//
// CRITICAL embedding convention: embeddings follow the pattern's centroid chain
// (emb(P) = mean of A/B embs, emb(A) = mean of L1/L2 embs, emb(B) = mean of L3/L4
// embs) and leaves within a child get IDENTICAL embeddings with zero fidelities —
// REQUIRED because the first summarize's whole-tree DP fidelity recompute
// overwrites the hand-set fidelities, so RC2 draft-1 success (recomputed
// ‖fid(P)‖ ≈ 0.707 < floor 7.5) and the anchor tie-break order (lower id first,
// collect_anchors) both depend on this convention.
void build_epsilon_arena(core::Tree& t) {
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.5F, 0.5F});  // mean of emb(A), emb(B)
    t.add_node(std::move(p));                  // id 0

    core::Node a;
    a.text = "A";
    a.is_leaf = false;
    a.own_embedding = make_emb({1.0F, 0.0F});  // mean of L1, L2
    t.add_node(std::move(a));                  // id 1
    core::Node l1;
    l1.text = "L1 fact";
    l1.is_leaf = true;
    l1.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(l1));  // id 2
    core::Node l2;
    l2.text = "L2 fact";
    l2.is_leaf = true;
    l2.own_embedding = make_emb({1.0F, 0.0F});  // IDENTICAL to L1 (score tie)
    t.add_node(std::move(l2));                  // id 3

    core::Node b;
    b.text = "B";
    b.is_leaf = false;
    b.own_embedding = make_emb({0.0F, 1.0F});  // mean of L3, L4
    t.add_node(std::move(b));                  // id 4
    core::Node l3;
    l3.text = "L3 fact";
    l3.is_leaf = true;
    l3.own_embedding = make_emb({0.0F, 1.0F});
    t.add_node(std::move(l3));  // id 5
    core::Node l4;
    l4.text = "L4 fact";
    l4.is_leaf = true;
    l4.own_embedding = make_emb({0.0F, 1.0F});  // IDENTICAL to L3 (score tie)
    t.add_node(std::move(l4));                  // id 6

    t.node(0).child_ids = {1, 4};
    t.node(1).child_ids = {2, 3};
    t.node(4).child_ids = {5, 6};
    t.set_root(0);

    // Hand-set fidelity/loss — the ε-gate and RC2-floor inputs. Every node needs
    // an ambient-dimension fidelity (the anchor walk / floor demand it). NEVER
    // recomputed before the pass; the pass's own summarize recomputes the
    // whole-tree DP after its draft, which is fine.
    t.node(0).fidelity = {0.0F, 0.0F};
    t.node(0).loss = 15.0F;
    t.node(1).fidelity = {5.0F, 0.0F};
    t.node(1).loss = 0.0F;
    t.node(2).fidelity = {0.0F, 0.0F};
    t.node(3).fidelity = {0.0F, 0.0F};
    t.node(4).fidelity = {0.0F, 5.0F};
    t.node(4).loss = 0.0F;
    t.node(5).fidelity = {0.0F, 0.0F};
    t.node(6).fidelity = {0.0F, 0.0F};
    core::compute_subtree_depths(t);
}

// The ε-gate fixture: the purpose-built arena saved to a temp-file store, served
// with the given calibration and α₁ (mirrors ServerFixture but builds the epsilon
// arena — the G6 arena cannot exercise the ε gate, see build_epsilon_arena).
struct EpsilonFixture {
    TempDb db;
    store::SqliteTreeStore store;
    core::Tree tree;
    FakeEmbedder embedder;
    core::Calibration calib;
    std::optional<FakeLLM> llm;
    std::optional<std::reference_wrapper<const maintain::TargetLLM>> llm_ref;
    mcp::McpServer server;

    EpsilonFixture(const core::Calibration& cal, bool engage_llm,
                   std::vector<std::string> script, float alpha_1)
        : store(db.path), calib(cal),
          server(mcp::McpServerInfo{"tree-rag-mcp-tools-test", "0.0.0"}) {
        build_epsilon_arena(tree);
        store.save_tree(tree);
        if (engage_llm) {
            llm.emplace(std::move(script));
            llm_ref.emplace(*llm);
        }
        tree_rag::app::register_default_tools(server, tree, embedder, store, llm_ref,
                                              calib, /*default_budget=*/4096, alpha_1);
    }
};

// -----------------------------------------------------------------------------------
// Harness helpers
// -----------------------------------------------------------------------------------

nlohmann::json send(mcp::McpServer& server, std::string_view line, const char* tag) {
    const std::optional<std::string> response = server.handle_line(line);
    CHECK(response.has_value(), "expected a response line", tag);
    if (!response.has_value()) {
        return nlohmann::json();
    }
    return nlohmann::json::parse(*response);
}

const std::string tool_text(const nlohmann::json& response) {
    return response["result"]["content"][0]["text"].get<std::string>();
}

bool is_tool_error(const nlohmann::json& response) {
    return response["result"].contains("isError") &&
           response["result"]["isError"] == true;
}

const core::Calibration kRetrieveCal{/*beta=*/1.0F, /*tau=*/0.5F, /*loss=*/1.0F,
                                     /*fidelity=*/1.0F};
const core::Calibration kStaleCal{/*beta=*/1.0F, /*tau=*/0.5F, /*loss=*/100.0F,
                                  /*fidelity=*/100.0F};

// -----------------------------------------------------------------------------------
// (a) retrieve: happy path + budget honoring
// -----------------------------------------------------------------------------------

void run_retrieve_happy_path() {
    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*engage_llm=*/false, {});
    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"retrieve","arguments":{"prompt":"how does the user manage their developer tooling?"}}})",
        "retrieve happy");
    CHECK(!is_tool_error(response), "a clean retrieve must not be an error result",
          "retrieve happy");
    const std::string context = tool_text(response);
    CHECK(context.find("L1 fact") != std::string::npos &&
              context.find("L2 fact") != std::string::npos &&
              context.find("C2") != std::string::npos,
          "the default-budget cut {L1, L2, C2} must appear in the context",
          "retrieve happy");
    CHECK(context.find("C1") == std::string::npos,
          "C1 is not-capable: its own text must not appear at the default budget",
          "retrieve happy");
}

void run_retrieve_explicit_budget() {
    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*engage_llm=*/false, {});
    // A budget of 2 cannot hold L1+L2+C2 (3 tokens): C2's overflow surfaces to the
    // ROOT frame (C2 is a child of P, not of C1), so the whole P frame collapses to
    // the root {P} at 1 token — the explicit budget must be honored.
    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"retrieve","arguments":{"prompt":"prompt","budget":2}}})",
        "retrieve budget 2");
    CHECK(!is_tool_error(response), "a bounded retrieve must not be an error result",
          "retrieve budget 2");
    const std::string context = tool_text(response);
    CHECK(context.find("P") != std::string::npos,
          "budget 2 must collapse the root frame to the root representative",
          "retrieve budget 2");
    CHECK(context.find("L1 fact") == std::string::npos &&
              context.find("L2 fact") == std::string::npos &&
              context.find("C1") == std::string::npos,
          "budget 2 must drop every node that no longer fits", "retrieve budget 2");
}

// -----------------------------------------------------------------------------------
// (b) retrieve: dispatch validation (-32602) vs semantic rejection (isError)
// -----------------------------------------------------------------------------------

void run_retrieve_validation_split() {
    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*engage_llm=*/false, {});

    // Missing required prompt -> -32602 (dispatch, schema-required).
    const nlohmann::json missing = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"retrieve","arguments":{}}})",
        "retrieve missing prompt");
    CHECK(missing.contains("error") && missing["error"]["code"] == mcp::kInvalidParams,
          "missing required prompt must be a dispatch -32602", "retrieve missing prompt");

    // Wrong-typed prompt (42) -> -32602 (dispatch, schema-type).
    const nlohmann::json wrong_type = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"retrieve","arguments":{"prompt":42}}})",
        "retrieve prompt 42");
    CHECK(wrong_type.contains("error") &&
              wrong_type["error"]["code"] == mcp::kInvalidParams,
          "a non-string prompt must be a dispatch -32602", "retrieve prompt 42");

    // Empty-string prompt passes dispatch (present, string) but is a SEMANTIC
    // rejection -> isError tool result.
    const nlohmann::json empty = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"retrieve","arguments":{"prompt":""}}})",
        "retrieve empty prompt");
    CHECK(!empty.contains("error") && is_tool_error(empty),
          "an empty prompt must be a handler-level isError result",
          "retrieve empty prompt");
    CHECK(tool_text(empty).find("prompt must not be empty") != std::string::npos,
          "the isError text must explain the empty-prompt rejection",
          "retrieve empty prompt");

    // Budget 0 and negative budget pass dispatch (integers) but are rejected at the
    // handler boundary -> isError.
    const nlohmann::json budget_zero = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"retrieve","arguments":{"prompt":"p","budget":0}}})",
        "retrieve budget 0");
    CHECK(!budget_zero.contains("error") && is_tool_error(budget_zero),
          "budget 0 must be a handler-level isError result", "retrieve budget 0");
    CHECK(tool_text(budget_zero).find("budget must be at least 1") != std::string::npos,
          "the isError text must explain the budget rejection", "retrieve budget 0");

    const nlohmann::json budget_negative = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"retrieve","arguments":{"prompt":"p","budget":-5}}})",
        "retrieve budget negative");
    CHECK(!budget_negative.contains("error") && is_tool_error(budget_negative),
          "a negative budget must be a handler-level isError result",
          "retrieve budget negative");

    // Wrong-typed budget (string) -> -32602 (dispatch, schema-type).
    const nlohmann::json budget_string = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"retrieve","arguments":{"prompt":"p","budget":"lots"}}})",
        "retrieve budget string");
    CHECK(budget_string.contains("error") &&
              budget_string["error"]["code"] == mcp::kInvalidParams,
          "a non-integer budget must be a dispatch -32602", "retrieve budget string");
}

// -----------------------------------------------------------------------------------
// (c) trigger_maintain: LLM disengaged -> isError; engaged -> full pass + reload
// -----------------------------------------------------------------------------------

void run_trigger_maintain_disengaged() {
    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*engage_llm=*/false, {});
    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"trigger_maintain","arguments":{}}})",
        "maintain disengaged");
    CHECK(!response.contains("error") && is_tool_error(response),
          "trigger_maintain without an LLM must be an isError result",
          "maintain disengaged");
    CHECK(tool_text(response).find("TargetLLM not configured") != std::string::npos,
          "the isError text must point at --llm-base-url", "maintain disengaged");
}

void run_trigger_maintain_engaged() {
    // The G6 script: C1 consumes two RC2 drafts (both fail their 0 floor — leaf
    // children), then P's step-3 regroup of the flagged C1 consumes one cluster
    // call whose single group holds all of S (no-change short-circuit).
    ServerFixture fx(kStaleCal, /*default_budget=*/4096, /*engage_llm=*/true,
                     {"bad1", "bad2", "Group 1: 2; 3"});
    CHECK(floats_close(fx.calib.loss_baseline, 100.0F),
          "precondition: the server serves stale baselines", "maintain engaged");

    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"trigger_maintain","arguments":{}}})",
        "maintain engaged");
    CHECK(!response.contains("error") && !is_tool_error(response),
          "an engaged trigger_maintain must succeed", "maintain engaged");

    const std::string summary = tool_text(response);
    CHECK(summary.find("nodes_processed=2") != std::string::npos,
          "C1 + P must be processed under the fresh (0, 0) baselines",
          "maintain engaged");
    CHECK(summary.find("restructure_pending=true") != std::string::npos,
          "C1's failed RC2 floor must escalate restructure", "maintain engaged");
    CHECK(summary.find("errors=0") != std::string::npos,
          "the pass must report no isolated errors", "maintain engaged");

    CHECK(fx.llm.has_value() && fx.llm->call_count() == 3,
          "the pass must consume exactly the scripted calls (2 drafts + 1 cluster)",
          "maintain engaged");

    // The handler reloads the freshly-persisted baselines into calib: the stale
    // (100, 100) must be replaced by the refreshed medians (0, 0).
    CHECK(floats_close(fx.calib.loss_baseline, 0.0F),
          "calib.loss_baseline must be reloaded from the store after the pass",
          "maintain engaged");
    CHECK(floats_close(fx.calib.fidelity_baseline, 0.0F),
          "calib.fidelity_baseline must be reloaded too", "maintain engaged");

    // The pass persisted: reopen the store and verify the arena round-trips with
    // C1's rewritten summary.
    store::SqliteTreeStore reader(fx.db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(!loaded.empty() && loaded.node(1).text == "bad2",
          "the pass's end-of-pass save must round-trip C1's new summary",
          "maintain engaged");
}

// The ε discriminator test (slice B6): ε = α₁ · fidelity_baseline is computed from
// the LIVE calib at handler entry (≤1 pass lag — the pass gates still run on the
// baselines trigger_maintain refreshes internally first). With kRetrieveCal
// (fidelity_baseline 1.0, α₁ = 1.0) ε = 1.0 ≤ ‖fid(A)‖ = 5 -> A's anchor block
// appears in the draft prompt; with kStaleCal (fidelity_baseline 100.0) ε = 100.0
// > 5 -> no anchor block at all. Both runs gate identically (fresh medians loss 0,
// fid 5): only P breaches (15 > 2·0); A/B never do (0 !> 0, 5 < 2·5).
void run_trigger_maintain_epsilon_gate() {
    // ε = 1.0: A and B qualify; the identical-embedding leaves tie-break by lower
    // arena id (L1 then L2, L3 then L4).
    {
        EpsilonFixture fx(kRetrieveCal, /*engage_llm=*/true, {"ok"},
                          /*alpha_1=*/1.0F);
        const nlohmann::json response = send(
            fx.server,
            R"({"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"trigger_maintain","arguments":{}}})",
            "maintain epsilon");
        CHECK(!response.contains("error") && !is_tool_error(response),
              "an engaged trigger_maintain must succeed", "maintain epsilon");
        CHECK(tool_text(response).find("nodes_processed=1") != std::string::npos,
              "only P breaches the fresh loss gate (15 > 2·0); A/B fail both legs",
              "maintain epsilon");
        CHECK(fx.llm.has_value() && fx.llm->call_count() == 1,
              "P's RC2 must succeed on draft 1 (floor 1.5·5 = 7.5 > recomputed "
              "‖fid(P)‖ ≈ 0.707)",
              "maintain epsilon");
        const std::string& user = fx.llm->requests()[0].messages[1].content;
        CHECK(user.find("Anchors for child 1: L1 fact; L2 fact") != std::string::npos,
              "ε = 1.0 must qualify A and emit its anchors in id-tie-break order",
              "maintain epsilon");
        CHECK(user.find("Anchors for child 2: L3 fact; L4 fact") != std::string::npos,
              "ε = 1.0 must qualify B the same way", "maintain epsilon");

        // The handler reloads the freshly-persisted baselines into calib: the
        // hand-set medians (loss 0, fid 5) must replace the served (1, 1).
        CHECK(floats_close(fx.calib.loss_baseline, 0.0F) &&
                  floats_close(fx.calib.fidelity_baseline, 5.0F),
              "the post-pass reload must expose the refreshed medians",
              "maintain epsilon");
    }

    // ε = 100.0: the same arena, the same gates — but no anchor block may reach
    // the draft prompt.
    {
        EpsilonFixture fx(kStaleCal, /*engage_llm=*/true, {"ok"},
                          /*alpha_1=*/1.0F);
        const nlohmann::json response = send(
            fx.server,
            R"({"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"trigger_maintain","arguments":{}}})",
            "maintain epsilon stale");
        CHECK(!response.contains("error") && !is_tool_error(response),
              "an engaged trigger_maintain must succeed", "maintain epsilon stale");
        CHECK(tool_text(response).find("nodes_processed=1") != std::string::npos,
              "the gates still run on fresh medians, not the stale ε baseline",
              "maintain epsilon stale");
        CHECK(fx.llm.has_value() && fx.llm->call_count() == 1,
              "P's RC2 must still succeed on draft 1", "maintain epsilon stale");
        const std::string& user = fx.llm->requests()[0].messages[1].content;
        CHECK(user.find("Anchors for child") == std::string::npos,
              "ε = 100.0 must gate A and B out: no anchor block in the draft prompt",
              "maintain epsilon stale");
        CHECK(user.find("Child 1: A") != std::string::npos &&
                  user.find("Child 2: B") != std::string::npos,
              "the child summary lines must still be present without anchors",
              "maintain epsilon stale");
    }
}

void run_trigger_maintain_extra_arguments_ignored() {
    // A bogus extra argument passes dispatch (unknown properties are ignored) and
    // the pass still runs to completion.
    ServerFixture fx(kStaleCal, /*default_budget=*/4096, /*engage_llm=*/true,
                     {"bad1", "bad2", "Group 1: 2; 3"});
    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"trigger_maintain","arguments":{"foo":1}}})",
        "maintain extra arg");
    CHECK(!response.contains("error") && !is_tool_error(response),
          "an extra unknown argument must not block the pass", "maintain extra arg");
    CHECK(tool_text(response).find("nodes_processed=2") != std::string::npos,
          "the pass must still process the gated nodes", "maintain extra arg");
}

}  // namespace

int main() {
    run_retrieve_happy_path();
    run_retrieve_explicit_budget();
    run_retrieve_validation_split();
    run_trigger_maintain_disengaged();
    run_trigger_maintain_engaged();
    run_trigger_maintain_epsilon_gate();
    run_trigger_maintain_extra_arguments_ignored();

    if (g_failures == 0) {
        std::printf("tree-rag-mcp-tools-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "tree-rag-mcp-tools-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
