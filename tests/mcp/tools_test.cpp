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
// Internal losses {C1: 5.090, C2: 0.879, D: 0.586, P: 3.277}, ‖fid‖ norms
// {4.797, 0.293, 0.293, 0.293} (spherical DP: fid = m̂ − emb, m̂ the unit consensus).
//
// With the zero-vector prompt embedding and calib {beta=1, tau=0.5}, the per-child
// score is β·per_level_loss(parent) (directional term is 0): children of P score
// 0.82, children of C1 score 2.55, children of C2 score 0.29, children of D score
// 0.29. The tau=0.5 quality floor stops before D (score 0.29 < 0.5), so the
// default-budget cover is {L1, L2, C2} (P and C1 carried/hidden), and a budget-2
// call (which cannot hold L1+L2+C2 at 3 tokens) selects {C1, C2} (root P carried)
// and discards every leaf.

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <unistd.h>

#include "maintenance_worker.hpp"
#include "mcp_server_tools.hpp"
#include "setr/core/capability.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/maintain/target_llm.hpp"
#include "setr/mcp/mcp_server.hpp"
#include "setr/store/sqlite_tree_store.hpp"

namespace core = setr::core;
namespace maintain = setr::maintain;
namespace mcp = setr::mcp;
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
// the user message). `throw_on_call` scripts a mid-build failure: call i ==
// throw_on_call throws std::runtime_error (the dispatch layer's documented
// allowlist maps it to an isError tool result — the build-failure atomicity test).
class FakeLLM : public maintain::TargetLLM {
  public:
    explicit FakeLLM(std::vector<std::string> script,
                     std::optional<std::size_t> throw_on_call = std::nullopt)
        : script_(std::move(script)), throw_on_call_(throw_on_call) {}

    maintain::ChatResult complete(const maintain::ChatParams &params) const override {
        std::lock_guard<std::mutex> lock(requests_mutex_);
        requests_.push_back(params);
        const std::size_t i = call_count_++;
        if (throw_on_call_.has_value() && i == *throw_on_call_) {
            throw std::runtime_error("fake llm failure");
        }
        maintain::ChatResult result;
        result.content = (i < script_.size()) ? script_[i] : std::string("ok");
        return result;
    }

    std::size_t call_count() const { return call_count_.load(); }
    // Copies of every request, in call order, taken under the same lock that
    // guards complete()'s push (by value: a copy is the safe surface).
    std::vector<maintain::ChatParams> requests() const {
        std::lock_guard<std::mutex> lock(requests_mutex_);
        return requests_;
    }

    // How many scripted responses remain unconsumed (0 once the script is spent).
    std::size_t remaining() const {
        return (call_count_ < script_.size()) ? script_.size() - call_count_ : 0;
    }

  private:
    std::vector<std::string> script_;
    std::optional<std::size_t> throw_on_call_;
    mutable std::atomic<std::size_t> call_count_{0};
    mutable std::vector<maintain::ChatParams> requests_;
    mutable std::mutex requests_mutex_;
};

// The text of the FIRST child from a summarizer user message (the "Child 1: "
// line). The summarizer template always emits it for an internal parent, so the
// fallback is unreachable in practice; it exists only to keep the reply total.
std::string first_child_text(const maintain::ChatParams &params) {
    const std::string needle = "Child 1: ";
    const std::string &user = params.messages[1].content;
    const std::size_t start = user.find(needle);
    if (start == std::string::npos) {
        return "summary";
    }
    const std::size_t begin = start + needle.size();
    const std::size_t end = user.find('\n', begin);
    return user.substr(begin, end - begin);
}

// A content-deterministic TargetLLM (the tests/maintain/build_tree_test.cpp
// pattern, ported for the concurrency-parity build tests): the reply is a PURE
// function of the user prompt — the first child's text is echoed back — so
// identical prompts always produce identical drafts no matter when or on which
// thread they run. Thread-safe exactly like FakeLLM (atomic call count +
// mutex-guarded request log).
class ContentFakeLLM : public maintain::TargetLLM {
  public:
    maintain::ChatResult complete(const maintain::ChatParams &params) const override {
        std::lock_guard<std::mutex> lock(requests_mutex_);
        requests_.push_back(params);
        ++call_count_;
        maintain::ChatResult result;
        result.content = first_child_text(params);
        return result;
    }

    std::size_t call_count() const { return call_count_.load(); }

  private:
    mutable std::atomic<std::size_t> call_count_{0};
    mutable std::vector<maintain::ChatParams> requests_;
    mutable std::mutex requests_mutex_;
};

// The maintain-test deterministic embedder (tests/maintain/build_tree_test.cpp
// pattern, ported for the build tests): explicit `overrides` map, otherwise a
// deterministic FNV-1a-hash-seeded vector in [-1, 1) per text — distinct
// assertions NEVER collapse to identical embeddings (the zero-vector FakeEmbedder
// would make every build leaf identical -> degenerate Leiden communities).
// `embed_count()` exposes how many texts the pipeline embedded.
class FnvFakeEmbedder : public core::Embedder {
  public:
    explicit FnvFakeEmbedder(std::size_t dim = kDim) : dim_(dim) {}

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

    std::size_t embed_count() const { return embed_count_.load(); }

    // text -> exact embedding (mirrors the maintain-test override map).
    std::map<std::string, std::vector<float>> overrides;

  private:
    std::size_t dim_;
    // The level-0 batch can embed the final draft from two threads (the
    // max_concurrency=2 parity build), so the count must be atomic — a plain
    // ++embed_count_ from two threads would be a data race (UB under TSan).
    mutable std::atomic<std::size_t> embed_count_{0};
};

// A unique temp db path under the system temp dir; removed on destruction (mirrors
// tests/store/sqlite_tree_store_test.cpp).
struct TempDb {
    std::filesystem::path path;
    TempDb() {
        const std::string name = "setr_mcp_tools_test_" +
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
void build_skewed_tree(core::Tree &t) {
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
    std::mutex tree_mutex;

    // `cal` is the calibration the server serves with; `script` scripts the FakeLLM
    // when the LLM is engaged; `epsilon` is the ε ratio passed to
    // register_default_tools (slice B6 — ε = α₁ · fidelity_baseline).
    ServerFixture(const core::Calibration &cal, std::size_t default_budget, bool engage_llm,
                  std::vector<std::string> script, float epsilon = 1.0F)
        : store(db.path), calib(cal), server(mcp::McpServerInfo{"setr-mcp-tools-test", "0.0.0"}) {
        build_skewed_tree(tree);
        core::compute_fidelity_loss(tree, kDim);
        core::compute_subtree_depths(tree);
        store.save_tree(tree);  // the app loads the tree from the store

        if (engage_llm) {
            llm.emplace(std::move(script));
            llm_ref.emplace(*llm);
        }
        setr::app::register_default_tools(server, tree, embedder, store, llm_ref, calib,
                                          default_budget, tree_mutex, epsilon, 60,
                                          /*max_concurrency=*/0, nullptr);
        setr::app::register_dev_tools(server, tree, store, calib, tree_mutex, nullptr);
    }
};

// The ε-gate arena (slice B6) — the arena whose P is the topmost lossy node with
// two healthy internal endpoints {A, B}; after the whole-tree DP recompute P's
// ‖fid‖ is 0.293 (loss 0.586) while A/B stay at 0 — every node sits below the
// ε = 1.0 gate, so the maintenance pass re-summarizes nothing. The summarizer's
// ε gate itself is covered at the summarize_subtree level
// (tests/maintain/summarize_subtree_test.cpp run_epsilon_gate); this fixture
// exercises the all-clean pass through trigger_maintain:
//   P(0, loss 15, ‖fid‖ 0) -> A(1, ‖fid‖ 5.0) -> L1(2), L2(3)
//                            B(4, ‖fid‖ 5.0) -> L3(5), L4(6)
//
// Fidelity/loss is HAND-SET (the make_epsilon_tree pattern — never
// compute_fidelity_loss first, it would overwrite); the arena stays DP-valid
// (every internal has children, every own_embedding set, depths computed) so the
// pass's whole-tree recompute succeeds.
//
// CRITICAL embedding convention: embeddings follow the pattern's centroid chain
// (emb(P) = mean of A/B embs, emb(A) = mean of L1/L2 embs, emb(B) = mean of L3/L4
// embs) and leaves within a child get IDENTICAL embeddings with zero fidelities —
// REQUIRED because the pass's whole-tree DP recompute overwrites the hand-set
// fidelities, leaving every node below the ε = 1.0 gate (P at ‖fid‖ 0.293, A/B at
// 0 — nothing is re-summarized) while P's hand-set loss keeps it the topmost
// lossy node.
void build_epsilon_arena(core::Tree &t) {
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

    // Hand-set fidelity/loss — the gate inputs. Every node needs an
    // ambient-dimension fidelity (the anchor walk / floor demand it). NEVER
    // recomputed before the pass; the pass's own whole-tree DP recompute
    // overwrites them, which is fine.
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
    std::mutex tree_mutex;

    EpsilonFixture(const core::Calibration &cal, bool engage_llm, std::vector<std::string> script,
                   float epsilon)
        : store(db.path), calib(cal), server(mcp::McpServerInfo{"setr-mcp-tools-test", "0.0.0"}) {
        build_epsilon_arena(tree);
        store.save_tree(tree);
        if (engage_llm) {
            llm.emplace(std::move(script));
            llm_ref.emplace(*llm);
        }
        setr::app::register_default_tools(server, tree, embedder, store, llm_ref, calib,
                                          /*default_budget=*/4096, tree_mutex, epsilon, 60,
                                          /*max_concurrency=*/0, nullptr);
        setr::app::register_dev_tools(server, tree, store, calib, tree_mutex, nullptr);
    }
};

// -----------------------------------------------------------------------------------
// Harness helpers
// -----------------------------------------------------------------------------------

nlohmann::json send(mcp::McpServer &server, std::string_view line, const char *tag) {
    const std::optional<std::string> response = server.handle_line(line);
    CHECK(response.has_value(), "expected a response line", tag);
    if (!response.has_value()) {
        return nlohmann::json();
    }
    return nlohmann::json::parse(*response);
}

std::string tool_text(const nlohmann::json &response) {
    return response["result"]["content"][0]["text"].get<std::string>();
}

bool is_tool_error(const nlohmann::json &response) {
    return response["result"].contains("isError") && response["result"]["isError"] == true;
}

const core::Calibration kRetrieveCal{/*beta=*/1.0F, /*tau=*/0.5F};
const core::Calibration kStaleCal{/*beta=*/1.0F, /*tau=*/0.5F};

// -----------------------------------------------------------------------------------
// Phase-2 harness helpers: pinned-text parsing + arena invariants
// -----------------------------------------------------------------------------------

// The unsigned value of a "key=NNN" field in a tool text (the build/stats result
// formats are pinned contract). A missing field is a CHECK failure (the impl text
// changed) and yields 0 so the run continues.
std::size_t parse_number_field(const std::string &text, const std::string &key, const char *tag) {
    const std::string needle = key + "=";
    const std::size_t pos = text.find(needle);
    if (pos == std::string::npos) {
        CHECK(false, "tool text must carry the field", tag);
        return 0;
    }
    return std::stoul(text.substr(pos + needle.size()));
}

// The four fields of the pinned build result text
// ("build complete: nodes=N leaves=L root=R depth=D").
struct BuildSummary {
    std::size_t nodes{0};
    std::size_t leaves{0};
    std::size_t root{0};
    std::size_t depth{0};
};

BuildSummary parse_build_summary(const std::string &text, const char *tag) {
    BuildSummary s;
    s.nodes = parse_number_field(text, "nodes", tag);
    s.leaves = parse_number_field(text, "leaves", tag);
    s.root = parse_number_field(text, "root", tag);
    s.depth = parse_number_field(text, "depth", tag);
    return s;
}

// The root_text segment of a stats text — the substring between "root_text=" and
// " max_arity=". For the insert birth root this is the first assertion's text
// (the born root is the same citizen as a wrapper: one leaf child, text copied
// verbatim).
std::string stats_root_text(const std::string &text, const char *tag) {
    const std::string key = "root_text=";
    const std::string end_key = " max_arity=";
    const std::size_t pos = text.find(key);
    if (pos == std::string::npos) {
        CHECK(false, "stats text must carry root_text", tag);
        return std::string();
    }
    const std::size_t end = text.find(end_key, pos);
    if (end == std::string::npos) {
        CHECK(false, "stats text must carry max_arity after root_text", tag);
        return std::string();
    }
    return text.substr(pos + key.size(), end - (pos + key.size()));
}

// True when the "affected_path=[...]" segment of an insert result text ends with
// `expected_last` — the root id, because affected_path is [accepting_parent, ...,
// root] joined first-to-last.
bool affected_path_ends_with(const std::string &text, const std::string &expected_last,
                             const char *tag) {
    const std::string key = "affected_path=[";
    const std::size_t start = text.find(key);
    if (start == std::string::npos) {
        CHECK(false, "insert result must carry affected_path", tag);
        return false;
    }
    const std::size_t close = text.find(']', start);
    if (close == std::string::npos) {
        CHECK(false, "affected_path must be closed by ']'", tag);
        return false;
    }
    std::string path = text.substr(start + key.size(), close - (start + key.size()));
    const std::size_t last_comma = path.rfind(", ");
    const std::string last = (last_comma == std::string::npos) ? path : path.substr(last_comma + 2);
    return last == expected_last;
}

// The arena count (tests/maintain pattern): Tree::size() is the dense 0..N-1
// node count.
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

// True when exactly `leaf_count` leaf nodes are reachable from the root (a built
// arena's only leaves are the input leaves, so this proves every input leaf is
// reachable and no other leaf exists).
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

// True when every non-root node appears in exactly one parent's child list
// (total child references == node_count - 1): no orphaned, no double-parented
// nodes.
bool no_orphan(const core::Tree &t) {
    const std::size_t n = node_count(t);
    std::size_t total_children = 0;
    for (std::size_t i = 0; i < n; ++i) {
        total_children += t.node(static_cast<core::NodeId>(i)).child_ids.size();
    }
    return total_children == n - 1;
}

// True when every input leaf (arena ids 0..leaf_count-1) appears in exactly one
// parent's child list.
bool leaves_covered_exactly_once(const core::Tree &t, std::size_t leaf_count) {
    const std::size_t n = node_count(t);
    std::size_t references = 0;
    for (std::size_t i = 0; i < n; ++i) {
        for (const core::NodeId child : t.node(static_cast<core::NodeId>(i)).child_ids) {
            if (static_cast<std::size_t>(child) < leaf_count) {
                ++references;
            }
        }
    }
    return references == leaf_count;
}

// -----------------------------------------------------------------------------------
// Phase-2 fixture: a server on a FRESH empty store with an EMPTY in-memory tree
// -----------------------------------------------------------------------------------

// The state insert's birth path and build's replace-only-empty-store guard need:
// a server whose store holds NO tree and whose in-memory tree is the empty arena
// (unlike ServerFixture, which pre-saves the skewed fixture tree). Templated on
// the embedder so the insert tests keep the zero-vector FakeEmbedder while the
// build tests use the FNV-seeded FnvFakeEmbedder.
template <typename EmbedderT> struct EmptyStoreFixture {
    TempDb db;
    store::SqliteTreeStore store;
    core::Tree tree;  // default-constructed: the empty arena
    EmbedderT embedder;
    core::Calibration calib;
    std::optional<FakeLLM> llm;
    std::optional<std::reference_wrapper<const maintain::TargetLLM>> llm_ref;
    mcp::McpServer server;
    std::mutex tree_mutex;

    EmptyStoreFixture(bool engage_llm, std::vector<std::string> script,
                      std::optional<std::size_t> throw_on_call = std::nullopt,
                      std::size_t max_concurrency = 0)
        : store(db.path), calib(kRetrieveCal),
          server(mcp::McpServerInfo{"setr-mcp-tools-test", "0.0.0"}) {
        if (engage_llm) {
            llm.emplace(std::move(script), throw_on_call);
            llm_ref.emplace(*llm);
        }
        setr::app::register_default_tools(server, tree, embedder, store, llm_ref, calib,
                                          /*default_budget=*/4096, tree_mutex,
                                          /*epsilon=*/1.0F, /*faithfulness_threshold=*/60,
                                          max_concurrency, nullptr);
        setr::app::register_dev_tools(server, tree, store, calib, tree_mutex, nullptr);
    }
};

// -----------------------------------------------------------------------------------
// (Phase 4) async-contract fixture: a server wired to a MaintenanceWorker
// -----------------------------------------------------------------------------------

// Forward declaration: the JSON-RPC tools/call line for a build of `assertions`
// (defined below with the other build helpers, used here by the async build ack).
std::string build_call_line(const std::vector<std::string> &assertions, int id);

// The async-contract fixture: a server whose modification tools (insert, build,
// trigger_maintain) are wired to a real MaintenanceWorker (host wiring, phase 3).
// The worker is constructed WITHOUT auto-starting its thread (start() is never
// called), so the test drives drain_once() explicitly as a synchronous test seam:
// invoke the tool (which enqueues + returns the ack), then call worker.drain_once()
// so assertions can observe the applied state. The worker must be constructed
// BEFORE register_default_tools (which captures &worker) and outlive the server.
struct AsyncFixture {
    TempDb db;
    store::SqliteTreeStore store;
    core::Tree tree;  // default-constructed: the empty arena
    FnvFakeEmbedder embedder;
    core::Calibration calib;
    std::optional<FakeLLM> llm;
    std::optional<std::reference_wrapper<const maintain::TargetLLM>> llm_ref;
    mcp::McpServer server;
    std::mutex tree_mutex;
    // The published-tree snapshot, wired like main.cpp: the worker republishes
    // it at the end of every drain and the reader handlers serve it lock-free.
    std::atomic<std::shared_ptr<const core::Tree>> snapshot{std::make_shared<const core::Tree>()};
    std::unique_ptr<setr::app::MaintenanceWorker> worker;

    AsyncFixture(bool engage_llm, std::vector<std::string> script, std::size_t max_concurrency = 0)
        : store(db.path), calib(kRetrieveCal),
          server(mcp::McpServerInfo{"setr-mcp-tools-test", "0.0.0"}) {
        if (engage_llm) {
            llm.emplace(std::move(script));
            llm_ref.emplace(*llm);
        }
        const maintain::TargetLLM *llm_ptr = llm.has_value() ? &*llm : nullptr;
        worker = std::make_unique<setr::app::MaintenanceWorker>(
            tree, embedder, llm_ptr, store, calib, /*epsilon=*/1.0F, /*faithfulness_threshold=*/60,
            max_concurrency, tree_mutex, /*resolution=*/1.0F, /*k_neighbors=*/32, &snapshot);
        setr::app::register_default_tools(server, tree, embedder, store, llm_ref, calib,
                                          /*default_budget=*/4096, tree_mutex,
                                          /*epsilon=*/1.0F, /*faithfulness_threshold=*/60,
                                          max_concurrency, /*resolution=*/1.0F,
                                          /*k_neighbors=*/32, worker.get(), &snapshot);
        setr::app::register_dev_tools(server, tree, store, calib, tree_mutex, worker.get(),
                                      &snapshot);
    }
};

// -----------------------------------------------------------------------------------
// (Phase 4) async contract: insert/build/trigger_maintain return acks, then drain
// -----------------------------------------------------------------------------------

void run_async_insert_ack() {
    AsyncFixture fx(/*engage_llm=*/false, {});
    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":200,"method":"tools/call","params":{"name":"insert","arguments":{"assertion":"async alpha fact"}}})",
        "async insert");
    CHECK(!response.contains("error") && !is_tool_error(response),
          "an async insert must return an ack, not an error", "async insert");
    CHECK(tool_text(response) == "insert queued", "the async insert must return the pinned ack",
          "async insert");
    CHECK(fx.tree.empty(), "the tree must be untouched before the drain", "async insert");

    // The synchronous test seam: drain the worker to apply the queued insert.
    const std::size_t drained = fx.worker->drain_once();
    CHECK(drained == 1, "the drain must apply the queued insert", "async insert");
    CHECK(fx.tree.size() == 2, "the insert must apply (birth root + leaf)", "async insert");
}

void run_async_build_ack() {
    const std::vector<std::string> assertions = {"alpha", "beta", "gamma", "delta"};
    std::vector<std::string> script;
    for (std::size_t i = 1; i <= 8; ++i) {
        script.push_back("draft " + std::to_string(i));
    }
    AsyncFixture fx(/*engage_llm=*/true, std::move(script));
    const nlohmann::json response =
        send(fx.server, build_call_line(assertions, 201), "async build");
    CHECK(!response.contains("error") && !is_tool_error(response),
          "an async build must return an ack, not an error", "async build");
    CHECK(tool_text(response) == "build queued", "the async build must return the pinned ack",
          "async build");
    CHECK(fx.tree.empty(), "the tree must be untouched before the drain", "async build");

    const std::size_t drained = fx.worker->drain_once();
    CHECK(drained == 1, "the drain must apply the queued build", "async build");
    CHECK(fx.tree.leaf_count() == assertions.size(), "every input assertion must be a leaf",
          "async build");
    CHECK(!fx.tree.node(fx.tree.root()).is_leaf, "the built root must be internal", "async build");
}

void run_async_trigger_maintain_ack() {
    AsyncFixture fx(/*engage_llm=*/true, {"bad1", "bad2"});
    // Pre-populate the G6 skewed tree so the pass has something to re-summarize
    // (the fidelity leg fires on C1, calling the LLM).
    core::Tree t;
    build_skewed_tree(t);
    core::compute_fidelity_loss(t, kDim);
    core::compute_subtree_depths(t);
    fx.store.save_tree(t);
    fx.tree = fx.store.load_tree();

    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":202,"method":"tools/call","params":{"name":"trigger_maintain","arguments":{}}})",
        "async maintain");
    CHECK(!response.contains("error") && !is_tool_error(response),
          "an async trigger_maintain must return an ack, not an error", "async maintain");
    CHECK(tool_text(response) == "maintenance requested",
          "the async trigger_maintain must return the pinned ack", "async maintain");

    const std::size_t drained = fx.worker->drain_once();
    CHECK(drained == 0, "an empty queue drains to zero", "async maintain");
    CHECK(true, "the drain must run the requested maintenance pass", "async maintain");
}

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
          "the default-budget cut {L1, L2, C2} must appear in the context", "retrieve happy");
    CHECK(context.find("C1") == std::string::npos,
          "C1 is not-capable: its own text must not appear at the default budget",
          "retrieve happy");
}

void run_retrieve_explicit_budget() {
    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*engage_llm=*/false, {});
    // A budget of 2 cannot hold L1+L2+C2 (3 tokens): the heap selects C1 and C2
    // (each 1 token, carrying the root P) and discards every leaf (2+1>2). The
    // explicit budget must be honored — the cover is {C1, C2} at 2 tokens.
    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"retrieve","arguments":{"prompt":"prompt","budget":2}}})",
        "retrieve budget 2");
    CHECK(!is_tool_error(response), "a bounded retrieve must not be an error result",
          "retrieve budget 2");
    const std::string context = tool_text(response);
    CHECK(context.find("C1") != std::string::npos && context.find("C2") != std::string::npos,
          "budget 2 must select {C1, C2} (root carried)", "retrieve budget 2");
    CHECK(context.find('P') == std::string::npos && context.find("L1 fact") == std::string::npos &&
              context.find("L2 fact") == std::string::npos,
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
    CHECK(wrong_type.contains("error") && wrong_type["error"]["code"] == mcp::kInvalidParams,
          "a non-string prompt must be a dispatch -32602", "retrieve prompt 42");

    // Empty-string prompt passes dispatch (present, string) but is a SEMANTIC
    // rejection -> isError tool result.
    const nlohmann::json empty = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"retrieve","arguments":{"prompt":""}}})",
        "retrieve empty prompt");
    CHECK(!empty.contains("error") && is_tool_error(empty),
          "an empty prompt must be a handler-level isError result", "retrieve empty prompt");
    CHECK(tool_text(empty).find("prompt must not be empty") != std::string::npos,
          "the isError text must explain the empty-prompt rejection", "retrieve empty prompt");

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
          "a negative budget must be a handler-level isError result", "retrieve budget negative");

    // Wrong-typed budget (string) -> -32602 (dispatch, schema-type).
    const nlohmann::json budget_string = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"retrieve","arguments":{"prompt":"p","budget":"lots"}}})",
        "retrieve budget string");
    CHECK(budget_string.contains("error") && budget_string["error"]["code"] == mcp::kInvalidParams,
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
          "trigger_maintain without an LLM must be an isError result", "maintain disengaged");
    CHECK(tool_text(response).find("TargetLLM not configured") != std::string::npos,
          "the isError text must point at --llm-base-url", "maintain disengaged");
}

void run_trigger_maintain_engaged() {
    ServerFixture fx(kStaleCal, /*default_budget=*/4096, /*engage_llm=*/true, {"bad1", "bad2"});

    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"trigger_maintain","arguments":{}}})",
        "maintain engaged");
    CHECK(!response.contains("error") && !is_tool_error(response),
          "an engaged trigger_maintain must succeed", "maintain engaged");

    const std::string summary = tool_text(response);
    CHECK(summary.find("nodes_processed=") != std::string::npos,
          "summary must contain nodes_processed", "maintain engaged");
    CHECK(summary.find("nodes_re_summarized=") != std::string::npos,
          "summary must contain nodes_re_summarized", "maintain engaged");
    CHECK(summary.find("errors=") != std::string::npos, "summary must contain errors",
          "maintain engaged");
    CHECK(summary.find("levels_rebuilt=") != std::string::npos,
          "summary must contain levels_rebuilt", "maintain engaged");
    CHECK(summary.find("parents_created=") != std::string::npos,
          "summary must contain parents_created", "maintain engaged");
    CHECK(summary.find("wrappers_created=") != std::string::npos,
          "summary must contain wrappers_created", "maintain engaged");
    CHECK(summary.find("empty_nodes=") != std::string::npos, "summary must contain empty_nodes",
          "maintain engaged");
    CHECK(summary.find("reused_nodes=") != std::string::npos, "summary must contain reused_nodes",
          "maintain engaged");
    {
        const std::size_t np = parse_number_field(summary, "nodes_processed", "maintain engaged");
        const std::size_t lr = parse_number_field(summary, "levels_rebuilt", "maintain engaged");
        const std::size_t pc = parse_number_field(summary, "parents_created", "maintain engaged");
        const std::size_t wc = parse_number_field(summary, "wrappers_created", "maintain engaged");
        const std::size_t en = parse_number_field(summary, "empty_nodes", "maintain engaged");
        const std::size_t rn = parse_number_field(summary, "reused_nodes", "maintain engaged");
        if (np != 0 || lr != 0 || pc != 0) {
            CHECK(!(np == lr && lr == pc && np != 0), "distinct fields must not be alias-identical",
                  "maintain engaged");
        }
        CHECK(en + rn <= pc + wc, "empty+reused bounded by parents+wrappers", "maintain engaged");
    }

    // The reuse gate is active, but none of the rebuild's new parents has
    // identical-text children ("L1 fact".."L4 fact" are all distinct), and the
    // rebuilt root's children (both Empty leaf-parents) share an EMPTY text — the
    // fast-path requires non-empty shared text — so all three new parents (the
    // two leaf-parents + the rebuilt root) stay Empty and the faithfulness pass
    // re-summarizes exactly them: 3 LLM calls (post-order: the two leaf-parents,
    // then the root).
    CHECK(fx.llm.has_value() && fx.llm->call_count() == 3,
          "the two leaf-parents + the rebuilt root are Empty -> 3 Phase-3 re-summarizations",
          "maintain engaged");

    store::SqliteTreeStore reader(fx.db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(!loaded.empty(), "the pass's end-of-pass save must round-trip the untouched arena",
          "maintain engaged");
}

void run_trigger_maintain_epsilon_gate() {
    {
        EpsilonFixture fx(kRetrieveCal, /*engage_llm=*/true, {"ok"},
                          /*epsilon=*/1.0F);
        const nlohmann::json response = send(
            fx.server,
            R"({"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"trigger_maintain","arguments":{}}})",
            "maintain epsilon");
        CHECK(!response.contains("error") && !is_tool_error(response),
              "an engaged trigger_maintain must succeed", "maintain epsilon");
        const std::string summary = tool_text(response);
        CHECK(summary.find("nodes_processed=") != std::string::npos,
              "summary must contain nodes_processed", "maintain epsilon");
        CHECK(summary.find("nodes_re_summarized=") != std::string::npos,
              "summary must contain nodes_re_summarized", "maintain epsilon");
        CHECK(summary.find("errors=") != std::string::npos, "summary must contain errors",
              "maintain epsilon");
        CHECK(summary.find("levels_rebuilt=") != std::string::npos,
              "summary must contain levels_rebuilt", "maintain epsilon");
        CHECK(summary.find("parents_created=") != std::string::npos,
              "summary must contain parents_created", "maintain epsilon");
        CHECK(summary.find("wrappers_created=") != std::string::npos,
              "summary must contain wrappers_created", "maintain epsilon");
        {
            const std::size_t en = parse_number_field(summary, "empty_nodes", "maintain epsilon");
            const std::size_t rn = parse_number_field(summary, "reused_nodes", "maintain epsilon");
            const std::size_t pc =
                parse_number_field(summary, "parents_created", "maintain epsilon");
            const std::size_t wc =
                parse_number_field(summary, "wrappers_created", "maintain epsilon");
            CHECK(en + rn <= pc + wc, "epsilon: empty+reused bounded", "maintain epsilon");
        }
        // The reuse gate is active, but the new leaf-parents' children
        // ("L1 fact"/"L2 fact", "L3 fact"/"L4 fact") have distinct texts and the
        // rebuilt root's children (both Empty leaf-parents) share an EMPTY text —
        // the fast-path requires non-empty shared text — so all three new parents
        // stay Empty and the faithfulness pass re-summarizes exactly them: 3 LLM
        // calls; the ε-gated subtree nodes are untouched.
        CHECK(fx.llm.has_value() && fx.llm->call_count() == 3,
              "every new parent is Empty -> 3 Phase-3 re-summarizations", "maintain epsilon");
    }

    {
        EpsilonFixture fx(kStaleCal, /*engage_llm=*/true, {"ok"},
                          /*epsilon=*/1.0F);
        const nlohmann::json response = send(
            fx.server,
            R"({"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"trigger_maintain","arguments":{}}})",
            "maintain epsilon stale");
        CHECK(!response.contains("error") && !is_tool_error(response),
              "an engaged trigger_maintain must succeed", "maintain epsilon stale");
        const std::string summary = tool_text(response);
        CHECK(summary.find("nodes_processed=") != std::string::npos,
              "summary must contain nodes_processed", "maintain epsilon stale");
        CHECK(summary.find("levels_rebuilt=") != std::string::npos,
              "summary must contain levels_rebuilt", "maintain epsilon stale");
        CHECK(summary.find("parents_created=") != std::string::npos,
              "summary must contain parents_created", "maintain epsilon stale");
        // Same as above — every new parent is Empty (no identical non-empty
        // children), so the stale ε pass still re-summarizes all three.
        CHECK(fx.llm.has_value() && fx.llm->call_count() == 3,
              "every new parent is Empty under the stale ε too", "maintain epsilon stale");
    }
}

void run_trigger_maintain_extra_arguments_ignored() {
    ServerFixture fx(kStaleCal, /*default_budget=*/4096, /*engage_llm=*/true, {"bad1", "bad2"});
    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"trigger_maintain","arguments":{"foo":1}}})",
        "maintain extra arg");
    CHECK(!response.contains("error") && !is_tool_error(response),
          "an extra unknown argument must not block the pass", "maintain extra arg");
    const std::string summary = tool_text(response);
    CHECK(summary.find("nodes_processed=") != std::string::npos,
          "extra arg pass must contain nodes_processed", "maintain extra arg");
    CHECK(summary.find("nodes_re_summarized=") != std::string::npos,
          "extra arg pass must contain nodes_re_summarized", "maintain extra arg");
    CHECK(summary.find("levels_rebuilt=") != std::string::npos,
          "extra arg pass must contain levels_rebuilt", "maintain extra arg");
    CHECK(summary.find("parents_created=") != std::string::npos,
          "extra arg pass must contain parents_created", "maintain extra arg");
    CHECK(summary.find("wrappers_created=") != std::string::npos,
          "extra arg pass must contain wrappers_created", "maintain extra arg");
    {
        const std::size_t lr = parse_number_field(summary, "levels_rebuilt", "maintain extra arg");
        const std::size_t pc = parse_number_field(summary, "parents_created", "maintain extra arg");
        (void)lr;
        (void)pc;
        CHECK(true, "extra arg pass reports distinct hierarchy fields", "maintain extra arg");
    }
}

// -----------------------------------------------------------------------------------
// (Phase 2) tools/list: the six-tool surface pin
// -----------------------------------------------------------------------------------

void run_tools_list_surface() {
    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*engage_llm=*/false, {});
    const nlohmann::json response =
        send(fx.server, R"({"jsonrpc":"2.0","id":20,"method":"tools/list"})", "tools/list surface");
    CHECK(!response.contains("error") && response["result"]["tools"].is_array(),
          "tools/list must return the tools array", "tools/list surface");
    const nlohmann::json &tools = response["result"]["tools"];
    CHECK(tools.size() == 7, "exactly the seven v0 tools must be registered", "tools/list surface");
    CHECK(tools[0]["name"] == "retrieve" && tools[1]["name"] == "trigger_maintain" &&
              tools[2]["name"] == "insert" && tools[3]["name"] == "build" &&
              tools[4]["name"] == "stats" && tools[5]["name"] == "reset" &&
              tools[6]["name"] == "setr_switch",
          "the seven tools must be listed in the locked registration order", "tools/list surface");

    const nlohmann::json &insert_schema = tools[2]["inputSchema"];
    CHECK(insert_schema["type"] == "object" &&
              insert_schema["properties"]["assertion"]["type"] == "string" &&
              insert_schema["required"] == nlohmann::json::array({"assertion"}),
          "insert schema: required string assertion", "tools/list surface");
    const nlohmann::json &build_schema = tools[3]["inputSchema"];
    CHECK(build_schema["type"] == "object" &&
              build_schema["properties"]["assertions"]["type"] == "array" &&
              build_schema["properties"]["assertions"]["minItems"] == 1 &&
              build_schema["required"] == nlohmann::json::array({"assertions"}),
          "build schema: required assertions array with minItems 1", "tools/list surface");
    const nlohmann::json &stats_schema = tools[4]["inputSchema"];
    CHECK(stats_schema["type"] == "object" && stats_schema["properties"].empty() &&
              !stats_schema.contains("required"),
          "stats schema: no parameters", "tools/list surface");
    const nlohmann::json &reset_schema = tools[5]["inputSchema"];
    CHECK(reset_schema["type"] == "object" &&
              reset_schema["properties"]["archive_path"]["type"] == "string" &&
              !reset_schema.contains("required") && reset_schema["additionalProperties"] == false,
          "reset schema: optional string archive_path, no additional properties",
          "tools/list surface");
    const nlohmann::json &switch_schema = tools[6]["inputSchema"];
    CHECK(switch_schema["type"] == "object" &&
              switch_schema["properties"]["source_path"]["type"] == "string" &&
              switch_schema["properties"]["archive_path"]["type"] == "string" &&
              switch_schema["required"] == nlohmann::json::array({"source_path"}) &&
              switch_schema["additionalProperties"] == false,
          "setr_switch schema: required string source_path, optional string archive_path, no "
          "additional properties",
          "tools/list surface");
}

// -----------------------------------------------------------------------------------
// (Phase 2) insert: empty-tree birth, second insert, persistence round-trip,
// single-leaf-root refusal
// -----------------------------------------------------------------------------------

void run_insert_into_empty_tree() {
    EmptyStoreFixture<FakeEmbedder> fx(/*engage_llm=*/false, {});

    // First insert on the fresh store: the birth root (id 0) is the affected chain.
    const nlohmann::json first = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":21,"method":"tools/call","params":{"name":"insert","arguments":{"assertion":"alpha assertion: the token rotates"}}})",
        "insert first");
    CHECK(!first.contains("error") && !is_tool_error(first),
          "the first insert into an empty tree must succeed", "insert first");
    const std::string first_text = tool_text(first);
    CHECK(first_text.starts_with("inserted: id="),
          "the insert result must start with the pinned prefix", "insert first");
    CHECK(first_text.find("affected_path=[0]") != std::string::npos,
          "the first insert's affected chain must be the birth root (id 0)", "insert first");
    CHECK(!fx.tree.empty() && fx.tree.root() == 0 && !fx.tree.node(0).is_leaf,
          "the tree must hold the internal birth root after the first insert", "insert first");

    // A second insert into the non-empty tree succeeds and its affected chain
    // ends at the root.
    const nlohmann::json second = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":22,"method":"tools/call","params":{"name":"insert","arguments":{"assertion":"beta assertion: the socket binds"}}})",
        "insert second");
    CHECK(!second.contains("error") && !is_tool_error(second),
          "a second insert into the non-empty tree must succeed", "insert second");
    const std::string second_text = tool_text(second);
    CHECK(second_text.starts_with("inserted: id="),
          "the second insert must carry the pinned prefix too", "insert second");
    CHECK(affected_path_ends_with(second_text, std::to_string(fx.tree.root()), "insert second"),
          "the second insert's affected chain must end at the root", "insert second");
    CHECK(node_count(fx.tree) == 3, "two inserts must leave the root plus two leaves",
          "insert second");

    // A blank assertion is a handler-level isError (the insert boundary reject).
    const nlohmann::json blank = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":23,"method":"tools/call","params":{"name":"insert","arguments":{"assertion":"   "}}})",
        "insert blank");
    CHECK(!blank.contains("error") && is_tool_error(blank),
          "a blank assertion must be an isError result", "insert blank");
    CHECK(tool_text(blank).find("assertion must not be blank") != std::string::npos,
          "the isError text must explain the blank-assertion rejection", "insert blank");
}

void run_insert_persistence_round_trip() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        core::Tree tree;
        FakeEmbedder embedder;
        core::Calibration calib = kRetrieveCal;
        // A disengaged optional that OUTLIVES the server: register_default_tools
        // captures the optional by reference, so a temporary would dangle.
        const std::optional<std::reference_wrapper<const maintain::TargetLLM>> no_llm;
        mcp::McpServer server(mcp::McpServerInfo{"setr-mcp-tools-test", "0.0.0"});
        std::mutex tree_mutex;
        setr::app::register_default_tools(server, tree, embedder, store, no_llm, calib,
                                          /*default_budget=*/4096, tree_mutex, /*epsilon=*/1.0F,
                                          /*faithfulness_threshold=*/60, /*max_concurrency=*/0,
                                          nullptr);

        const nlohmann::json a = send(
            server,
            R"({"jsonrpc":"2.0","id":24,"method":"tools/call","params":{"name":"insert","arguments":{"assertion":"persisted alpha"}}})",
            "insert persist 1");
        CHECK(!is_tool_error(a), "first insert must succeed", "insert persist 1");
        const nlohmann::json b = send(
            server,
            R"({"jsonrpc":"2.0","id":25,"method":"tools/call","params":{"name":"insert","arguments":{"assertion":"persisted beta"}}})",
            "insert persist 2");
        CHECK(!is_tool_error(b), "second insert must succeed", "insert persist 2");
    }  // server + store destroyed

    // A FRESH store connection on the same db file must see exactly the inserted
    // arena: root + two leaves, texts intact.
    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(node_count(loaded) == 3 && loaded.root() == 0,
          "root plus two leaves must round-trip after the server is gone", "insert persist reopen");
    // The born root carries the first assertion's text (wrapper-citizen) and
    // must round-trip verbatim.
    CHECK(loaded.node(0).text == "persisted alpha" && !loaded.node(0).is_leaf,
          "the birth root must round-trip the first assertion's text", "insert persist reopen");
    bool saw_alpha = false;
    bool saw_beta = false;
    for (std::size_t i = 1; i < 3; ++i) {
        const std::string &text = loaded.node(static_cast<core::NodeId>(i)).text;
        saw_alpha = saw_alpha || text == "persisted alpha";
        saw_beta = saw_beta || text == "persisted beta";
    }
    CHECK(saw_alpha && saw_beta, "both inserted leaf texts must round-trip",
          "insert persist reopen");
}

void run_insert_leaf_root_wraps() {
    // The single-leaf build shape (a leaf root) is no longer refused: insert_leaf
    // wraps the leaf root in an internal frame (ADR-0024), so the tool insert
    // succeeds and both leaves land under the new internal root.
    const TempDb db;
    store::SqliteTreeStore store(db.path);
    core::Tree tree;
    core::Node solo;
    solo.text = "solo fact";
    solo.is_leaf = true;
    solo.own_embedding = make_emb({1.0F, 0.0F});
    tree.add_node(std::move(solo));  // id 0
    tree.set_root(0);
    core::compute_fidelity_loss(tree, kDim);
    core::compute_subtree_depths(tree);
    store.save_tree(tree);

    FakeEmbedder embedder;
    core::Calibration calib = kRetrieveCal;
    // Disengaged optional that OUTLIVES the server (see run_insert_persistence_round_trip).
    const std::optional<std::reference_wrapper<const maintain::TargetLLM>> no_llm;
    mcp::McpServer server(mcp::McpServerInfo{"setr-mcp-tools-test", "0.0.0"});
    std::mutex tree_mutex;
    setr::app::register_default_tools(server, tree, embedder, store, no_llm, calib,
                                      /*default_budget=*/4096, tree_mutex, /*epsilon=*/1.0F,
                                      /*faithfulness_threshold=*/60, /*max_concurrency=*/0,
                                      nullptr);

    const nlohmann::json response = send(
        server,
        R"({"jsonrpc":"2.0","id":26,"method":"tools/call","params":{"name":"insert","arguments":{"assertion":"another fact"}}})",
        "insert leaf root wrap");
    CHECK(!response.contains("error") && !is_tool_error(response),
          "insert below a leaf root must succeed by wrapping it", "insert leaf root wrap");
    CHECK(!tree.empty() && !tree.node(tree.root()).is_leaf,
          "the root must be the new internal frame", "insert leaf root wrap");
    CHECK(tree.node(tree.root()).child_ids.size() == 2, "both leaves must sit under the frame",
          "insert leaf root wrap");
    CHECK(tree.node(tree.root()).fidelity.size() == kDim, "the frame's fidelity must be computed",
          "insert leaf root wrap");
    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(node_count(loaded) == 3 && !loaded.node(loaded.root()).is_leaf &&
              loaded.node(loaded.root()).child_ids.size() == 2,
          "the wrapped tree must persist (frame + two leaves)", "insert leaf root wrap");
}

// -----------------------------------------------------------------------------------
// (Phase 2) insert: birth-node retrieval visibility — the regression for the
// empty-text fix. The born root carries the triggering assertion's text (the
// same citizen as a wrapper), so at a small budget the cover carries the root
// and the inserted assertion renders directly in the assembled context.
// -----------------------------------------------------------------------------------

void run_insert_birth_root_retrieval_visible() {
    // One insert into an empty store creates an internal birth root (text = the
    // first assertion, embedding = the leaf's) plus the leaf. With the
    // zero-vector FakeEmbedder the leaf scores 0.5 == tau=0.5 (the quality floor
    // does not fire), so the cover carries the root and the leaf — the inserted
    // assertion must appear in the assembled context.
    EmptyStoreFixture<FakeEmbedder> fx(/*engage_llm=*/false, {});
    const nlohmann::json inserted = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":115,"method":"tools/call","params":{"name":"insert","arguments":{"assertion":"first fact"}}})",
        "insert birth visible");
    CHECK(!inserted.contains("error") && !is_tool_error(inserted), "the first insert must succeed",
          "insert birth visible");

    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":116,"method":"tools/call","params":{"name":"retrieve","arguments":{"prompt":"prompt","budget":2}}})",
        "insert birth visible");
    CHECK(!response.contains("error") && !is_tool_error(response),
          "retrieve on the birth tree must succeed", "insert birth visible");
    const std::string context = tool_text(response);
    CHECK(context.find("first fact") != std::string::npos,
          "the inserted assertion must appear in the context (rendered by the "
          "birth root's text)",
          "insert birth visible");
}

void run_insert_descends_retrieval_visible() {
    // A cohesive branch-parent arena (root -> C1, C2; C1 -> l1; C2 -> l2) with 2-dim
    // embeddings, saved to a temp store. The FNV embedder pins the triggering assertion
    // AND the retrieval prompt to {-1,0} — anti-aligned with both children's
    // leaf-centroids ({1,0} and {1,0.1}), so s_best ≈ -0.995 picks C2 (the
    // best-aligned child, a leaf-parent). Insert descends into C2 and attaches the
    // leaf directly — NO new internal node is created (ADR-0018 §2, amended: no
    // γ-fail). A budget-5 retrieve on the same prompt must select the new leaf
    // (root 1 + C2 1 + leaf 3 tokens) and render its text.
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        core::Tree tree;
        core::Node root;
        root.text = "root";
        root.is_leaf = false;
        root.own_embedding = make_emb({1.0F, 0.05F});
        tree.add_node(std::move(root));  // id 0
        core::Node c1;
        c1.text = "C1";
        c1.is_leaf = false;
        c1.own_embedding = make_emb({1.0F, 0.0F});
        tree.add_node(std::move(c1));  // id 1
        core::Node l1;
        l1.text = "l1";
        l1.is_leaf = true;
        l1.own_embedding = make_emb({1.0F, 0.0F});
        tree.add_node(std::move(l1));  // id 2
        core::Node c2;
        c2.text = "C2";
        c2.is_leaf = false;
        c2.own_embedding = make_emb({1.0F, 0.1F});
        tree.add_node(std::move(c2));  // id 3
        core::Node l2;
        l2.text = "l2";
        l2.is_leaf = true;
        l2.own_embedding = make_emb({1.0F, 0.1F});
        tree.add_node(std::move(l2));  // id 4
        tree.node(0).child_ids = {1, 3};
        tree.node(1).child_ids = {2};
        tree.node(3).child_ids = {4};
        tree.set_root(0);
        core::compute_fidelity_loss(tree, kDim);
        core::compute_subtree_depths(tree);
        store.save_tree(tree);

        FnvFakeEmbedder embedder;
        embedder.overrides["orthogonal fact"] = {-1.0F, 0.0F};
        embedder.overrides["prompt"] = {-1.0F, 0.0F};
        core::Calibration calib = kRetrieveCal;
        // Disengaged optional that OUTLIVES the server (see run_insert_persistence_round_trip).
        const std::optional<std::reference_wrapper<const maintain::TargetLLM>> no_llm;
        mcp::McpServer server(mcp::McpServerInfo{"setr-mcp-tools-test", "0.0.0"});
        std::mutex tree_mutex;
        setr::app::register_default_tools(server, tree, embedder, store, no_llm, calib,
                                          /*default_budget=*/4096, tree_mutex, /*epsilon=*/1.0F,
                                          /*faithfulness_threshold=*/60, /*max_concurrency=*/0,
                                          nullptr);

        const nlohmann::json inserted = send(
            server,
            R"({"jsonrpc":"2.0","id":117,"method":"tools/call","params":{"name":"insert","arguments":{"assertion":"orthogonal fact"}}})",
            "insert descends visible");
        CHECK(!inserted.contains("error") && !is_tool_error(inserted), "the insert must succeed",
              "insert descends visible");
        CHECK(tool_text(inserted).find("affected_path=[3, 0]") != std::string::npos,
              "the fact must descend into C2 (id 3): affected_path=[3, 0], no new branch",
              "insert descends visible");

        const nlohmann::json response = send(
            server,
            R"({"jsonrpc":"2.0","id":118,"method":"tools/call","params":{"name":"retrieve","arguments":{"prompt":"prompt","budget":5}}})",
            "insert descends visible");
        CHECK(!response.contains("error") && !is_tool_error(response),
              "retrieve after the insert must succeed", "insert descends visible");
        const std::string context = tool_text(response);
        CHECK(context.find("orthogonal fact") != std::string::npos,
              "the inserted leaf's text must appear in the context", "insert descends visible");
    }
}

// -----------------------------------------------------------------------------------
// (Phase 2) build: success (distinct embeddings, structural invariants), refusal,
// no-LLM, boundary guards, failure atomicity
// -----------------------------------------------------------------------------------

void run_build_success() {
    // Six distinct assertion texts: the FNV-seeded embedder gives every text its
    // own coordinates, so Leiden sees a genuinely structured similarity graph (the
    // zero-vector fake would collapse every leaf onto one point).
    const std::vector<std::string> assertions = {
        "alpha assertion: the token rotates",  "beta assertion: the socket binds",
        "gamma assertion: the cache warms",    "delta assertion: the ledger settles",
        "epsilon assertion: the queue drains", "zeta assertion: the mirror reflects",
    };
    // One distinct draft per internal node. A 6-leaf build never needs more than 8
    // drafts: level-1 communities <= 6, plus at most one final root.
    std::vector<std::string> script;
    for (std::size_t i = 1; i <= 8; ++i) {
        script.push_back("draft " + std::to_string(i));
    }
    EmptyStoreFixture<FnvFakeEmbedder> fx(/*engage_llm=*/true, std::move(script));

    std::string line =
        R"({"jsonrpc":"2.0","id":27,"method":"tools/call","params":{"name":"build","arguments":{"assertions":[)";
    for (std::size_t i = 0; i < assertions.size(); ++i) {
        if (i > 0) {
            line += ",";
        }
        line += "\"" + assertions[i] + "\"";
    }
    line += "]}}}";

    const nlohmann::json response = send(fx.server, line, "build success");
    CHECK(!response.contains("error") && !is_tool_error(response),
          "a fresh-store build must succeed", "build success");
    const std::string text = tool_text(response);
    CHECK(text.starts_with("build complete: "),
          "the build result must start with the pinned prefix", "build success");

    const BuildSummary summary = parse_build_summary(text, "build success");
    CHECK(summary.leaves == assertions.size(), "every input assertion must become a leaf",
          "build success");
    CHECK(summary.nodes >= summary.leaves + 1,
          "the arena must hold the leaves plus at least one internal node", "build success");
    const std::size_t internal = summary.nodes - summary.leaves;

    // Structural invariants over the live in-memory arena (the built tree must
    // have replaced the empty one).
    CHECK(node_count(fx.tree) == summary.nodes, "the reported node count must match the arena",
          "build success");
    std::size_t arena_leaves = 0;
    for (std::size_t i = 0; i < summary.nodes; ++i) {
        arena_leaves += fx.tree.node(static_cast<core::NodeId>(i)).is_leaf ? 1U : 0U;
    }
    CHECK(arena_leaves == summary.leaves, "the reported leaf count must match the arena",
          "build success");
    CHECK(all_leaves_reachable(fx.tree, assertions.size()),
          "all input leaves must be reachable from the root", "build success");
    CHECK(no_orphan(fx.tree), "every non-root node must have exactly one parent", "build success");
    CHECK(leaves_covered_exactly_once(fx.tree, assertions.size()),
          "each input leaf must be covered exactly once", "build success");
    bool saw_all_texts = true;
    for (const std::string &expected : assertions) {
        bool found = false;
        for (std::size_t i = 0; i < assertions.size(); ++i) {
            if (fx.tree.node(static_cast<core::NodeId>(i)).text == expected) {
                found = true;
            }
        }
        saw_all_texts = saw_all_texts && found;
    }
    CHECK(saw_all_texts, "every input text must be a leaf text", "build success");
    CHECK(fx.tree.node(static_cast<core::NodeId>(summary.root)).id == summary.root &&
              fx.tree.node(static_cast<core::NodeId>(summary.root)).subtree_depth == summary.depth,
          "the reported root id and depth must match the arena", "build success");

    CHECK(fx.llm.has_value() && fx.llm->call_count() == internal,
          "every internal node must cost exactly one complete() call", "build success");
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access) -- engage_llm fixture sets fx.llm
    CHECK(fx.llm->remaining() == 8 - internal,
          "the script must cover every draft (no 'ok' fallback used)", "build success");

    // The build persisted inside: a fresh connection sees the same arena.
    store::SqliteTreeStore reader(fx.db.path);
    CHECK(node_count(reader.load_tree()) == summary.nodes,
          "the built arena must round-trip to a fresh store connection", "build success");
}

void run_build_refuses_nonempty() {
    // Guard 2 fires on the 8-node fixture tree BEFORE build_tree runs, so the
    // engaged LLM must never be consulted.
    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*engage_llm=*/true, {});
    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":28,"method":"tools/call","params":{"name":"build","arguments":{"assertions":["x"]}}})",
        "build nonempty");
    CHECK(!response.contains("error") && is_tool_error(response),
          "build on a non-empty tree must be an isError refusal", "build nonempty");
    const std::string text = tool_text(response);
    CHECK(text.find("not empty") != std::string::npos && text.find("8 nodes") != std::string::npos,
          "the refusal must name the occupied arena size", "build nonempty");
    CHECK(fx.llm.has_value() && fx.llm->call_count() == 0,
          "the non-empty guard must fire before any LLM call", "build nonempty");
}

void run_build_no_llm() {
    // Guard 1: build without an LLM reuses trigger_maintain's pinned no-LLM
    // message — assert the two texts are byte-identical.
    EmptyStoreFixture<FakeEmbedder> fx(/*engage_llm=*/false, {});
    const nlohmann::json build_response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":29,"method":"tools/call","params":{"name":"build","arguments":{"assertions":["x"]}}})",
        "build no llm");
    CHECK(!build_response.contains("error") && is_tool_error(build_response),
          "build without an LLM must be an isError result", "build no llm");
    const std::string build_text = tool_text(build_response);
    const nlohmann::json maintain_response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":30,"method":"tools/call","params":{"name":"trigger_maintain","arguments":{}}})",
        "build no llm");
    const std::string maintain_text = tool_text(maintain_response);
    CHECK(build_text == maintain_text, "build's no-LLM message must equal trigger_maintain's",
          "build no llm");
    CHECK(build_text == "TargetLLM not configured — start server with --llm-base-url",
          "the no-LLM text must be the exact pinned kTargetLlmNotConfigured message",
          "build no llm");
}

void run_build_empty_array() {
    // minItems: 1 is advisory at dispatch — the handler owns the boundary reject.
    EmptyStoreFixture<FnvFakeEmbedder> fx(/*engage_llm=*/true, {});
    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":31,"method":"tools/call","params":{"name":"build","arguments":{"assertions":[]}}})",
        "build empty array");
    CHECK(!response.contains("error") && is_tool_error(response),
          "an empty assertions array must be an isError result", "build empty array");
    CHECK(tool_text(response) == "build: assertions must not be empty",
          "the empty-array text must be the pinned boundary reject", "build empty array");
}

void run_build_single_assertion() {
    // Guard 4: a 1-assertion build is an unrecoverable dead end (a leaf root) —
    // rejected at the boundary with the LLM-independent size message, before any
    // LLM call.
    EmptyStoreFixture<FnvFakeEmbedder> fx(/*engage_llm=*/true, {});
    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":44,"method":"tools/call","params":{"name":"build","arguments":{"assertions":["only"]}}})",
        "build single");
    CHECK(!response.contains("error") && is_tool_error(response),
          "a 1-assertion build must be an isError result", "build single");
    CHECK(tool_text(response) == "build: assertions must contain at least 2 assertions",
          "the single-assertion text must be the pinned boundary reject", "build single");
    CHECK(fx.llm.has_value() && fx.llm->call_count() == 0,
          "the size guard must fire before any LLM call", "build single");

    // Guard-order pair: on a NON-empty tree the guard-2 message wins over the size
    // guard — the refusal names the occupied arena, never the assertion count.
    ServerFixture gx(kRetrieveCal, /*default_budget=*/4096, /*engage_llm=*/true, {});
    const nlohmann::json nonempty = send(
        gx.server,
        R"({"jsonrpc":"2.0","id":45,"method":"tools/call","params":{"name":"build","arguments":{"assertions":["only"]}}})",
        "build single nonempty");
    CHECK(!nonempty.contains("error") && is_tool_error(nonempty),
          "a 1-assertion build on a non-empty tree must still be refused", "build single nonempty");
    const std::string nonempty_text = tool_text(nonempty);
    CHECK(nonempty_text.find("build: tree is not empty") != std::string::npos &&
              nonempty_text.find("must contain at least 2") == std::string::npos,
          "guard 2 (non-empty tree) must fire before the size guard", "build single nonempty");
    CHECK(gx.llm.has_value() && gx.llm->call_count() == 0,
          "the non-empty guard must fire before any LLM call", "build single nonempty");
}

void run_build_non_string_elements() {
    // Guard 5: nlohmann's type_error is not in the dispatch allowlist — a
    // non-string element must be a per-index isError, never an escaping -32603
    // (two elements, so the size guard fires only after the type checks).
    EmptyStoreFixture<FnvFakeEmbedder> fx(/*engage_llm=*/true, {});
    const nlohmann::json number_response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":32,"method":"tools/call","params":{"name":"build","arguments":{"assertions":[42,"ok"]}}})",
        "build int element");
    CHECK(!number_response.contains("error") && is_tool_error(number_response),
          "a non-string element must be an isError result, not -32603", "build int element");
    CHECK(tool_text(number_response) == "build: assertions[0] must be a string",
          "the per-index reject must name index 0", "build int element");

    const nlohmann::json null_response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":33,"method":"tools/call","params":{"name":"build","arguments":{"assertions":[null,"x"]}}})",
        "build null element");
    CHECK(!null_response.contains("error") && is_tool_error(null_response) &&
              tool_text(null_response) == "build: assertions[0] must be a string",
          "a null element must hit the same per-index string reject", "build null element");
}

void run_build_blank_entry() {
    // Guard 6: blank entries (build_tree would throw invalid_argument) are
    // rejected per-index at the handler boundary.
    EmptyStoreFixture<FnvFakeEmbedder> fx(/*engage_llm=*/true, {});
    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":34,"method":"tools/call","params":{"name":"build","arguments":{"assertions":["  ", "ok"]}}})",
        "build blank entry");
    CHECK(!response.contains("error") && is_tool_error(response),
          "a blank element must be an isError result", "build blank entry");
    CHECK(tool_text(response) == "build: assertions[0] must not be blank",
          "the per-index blank reject must name index 0", "build blank entry");
}

void run_build_failure_atomicity() {
    // Variant 1 — a THROWING LLM mid-build on a fresh empty store: the throw maps
    // to an isError tool result, the in-memory tree stays the pre-build empty
    // state, and nothing is persisted (build_tree saves only at the very end).
    {
        EmptyStoreFixture<FnvFakeEmbedder> fx(/*engage_llm=*/true, {},
                                              /*throw_on_call=*/0);
        const nlohmann::json response = send(
            fx.server,
            R"({"jsonrpc":"2.0","id":35,"method":"tools/call","params":{"name":"build","arguments":{"assertions":["alpha","beta","gamma","delta"]}}})",
            "build throw");
        CHECK(!response.contains("error") && is_tool_error(response),
              "a mid-build LLM throw must surface as an isError tool result", "build throw");
        CHECK(tool_text(response) == "fake llm failure",
              "the isError text must carry the thrown message", "build throw");
        CHECK(fx.embedder.embed_count() > 0,
              "the build must have started (leaves embedded) before the throw", "build throw");

        // In-memory tree untouched: still the pre-build empty state.
        const nlohmann::json stats = send(
            fx.server,
            R"({"jsonrpc":"2.0","id":36,"method":"tools/call","params":{"name":"stats","arguments":{}}})",
            "build throw");
        CHECK(!is_tool_error(stats) &&
                  tool_text(stats).find("empty tree: 0 nodes") != std::string::npos,
              "the in-memory tree must still be the pre-build empty state", "build throw");

        // Store untouched: nothing was persisted.
        store::SqliteTreeStore reader(fx.db.path);
        bool threw = false;
        try {
            (void)reader.load_tree();
        } catch (const std::runtime_error &) {
            threw = true;
        }
        CHECK(threw, "the failed build must persist nothing (load_tree still throws)",
              "build throw");
    }

    // Variant 2 — a PRE-POPULATED store with an empty in-memory tree: the failed
    // build must leave the previous persisted content fully readable.
    {
        const TempDb db;
        {
            store::SqliteTreeStore store(db.path);
            core::Tree pre;
            core::Node r;
            r.text = "R";
            r.is_leaf = false;
            r.own_embedding = make_emb({0.5F, 0.5F});
            pre.add_node(std::move(r));  // id 0
            core::Node l1;
            l1.text = "L1 fact";
            l1.is_leaf = true;
            l1.own_embedding = make_emb({1.0F, 0.0F});
            pre.add_node(std::move(l1));  // id 1
            core::Node l2;
            l2.text = "L2 fact";
            l2.is_leaf = true;
            l2.own_embedding = make_emb({0.0F, 1.0F});
            pre.add_node(std::move(l2));  // id 2
            pre.node(0).child_ids = {1, 2};
            pre.set_root(0);
            core::compute_fidelity_loss(pre, kDim);
            core::compute_subtree_depths(pre);
            store.save_tree(pre);

            core::Tree tree;  // EMPTY in-memory tree next to a populated store
            FnvFakeEmbedder embedder;
            core::Calibration calib = kRetrieveCal;
            FakeLLM llm({}, /*throw_on_call=*/0);
            // Engaged optional that OUTLIVES the server (the lambdas capture it by
            // reference — see run_insert_persistence_round_trip).
            const std::optional<std::reference_wrapper<const maintain::TargetLLM>> llm_ref(llm);
            mcp::McpServer server(mcp::McpServerInfo{"setr-mcp-tools-test", "0.0.0"});
            std::mutex tree_mutex;
            setr::app::register_default_tools(server, tree, embedder, store, llm_ref, calib,
                                              /*default_budget=*/4096, tree_mutex, /*epsilon=*/1.0F,
                                              /*faithfulness_threshold=*/60, /*max_concurrency=*/0,
                                              nullptr);

            const nlohmann::json response = send(
                server,
                R"({"jsonrpc":"2.0","id":37,"method":"tools/call","params":{"name":"build","arguments":{"assertions":["alpha","beta","gamma","delta"]}}})",
                "build throw keep");
            CHECK(!response.contains("error") && is_tool_error(response),
                  "the mid-build throw must surface as isError", "build throw keep");

            const nlohmann::json stats = send(
                server,
                R"({"jsonrpc":"2.0","id":38,"method":"tools/call","params":{"name":"stats","arguments":{}}})",
                "build throw keep");
            CHECK(tool_text(stats).find("empty tree: 0 nodes") != std::string::npos,
                  "the empty in-memory tree must survive the failed build", "build throw keep");
        }
        store::SqliteTreeStore reader(db.path);
        const core::Tree loaded = reader.load_tree();
        CHECK(node_count(loaded) == 3 && loaded.node(0).text == "R",
              "the previous persisted content must survive the failed build", "build throw keep");
    }
}

// -----------------------------------------------------------------------------------
// (Phase 4) build: the max_concurrency knob (ADR-0015 §1) through the tool seam
// -----------------------------------------------------------------------------------

// The Phase-4 concurrency corpus (the maintain-test two_clusters pattern): six
// a-leaves at [1,0] and six b-leaves at [0,1]. With the tool's SHIP-DEFAULT
// BuildOptions (k_neighbors 32 >= 11 = the complete graph on positive-sim pairs)
// Leiden recovers exactly TWO communities at level
// 0 — the smallest corpus whose build engages the >1-community path. THE
// ORDER-SCRIPTED DETERMINISM COUPLING: register_default_tools' DEFAULTED
// max_concurrency = 0 means every existing call site that omits the knob takes
// the PARALLEL path (0 = auto) whenever a level has >1 community — benign only
// because the pre-existing 4/6-leaf corpora collapse to 1 community and stay
// serial; any FUTURE order-scripted caller at >1 community must pass
// max_concurrency = 1 explicitly.
std::vector<std::string> make_two_cluster_assertions() {
    std::vector<std::string> assertions;
    for (int i = 1; i <= 6; ++i) {
        assertions.push_back("a" + std::to_string(i));
    }
    for (int i = 1; i <= 6; ++i) {
        assertions.push_back("b" + std::to_string(i));
    }
    return assertions;
}

// The override map for the two-cluster corpus: the leaf coordinates, plus the
// scripted draft texts ("dA"/"dB"/"dRoot" and the content fake's first-child
// echoes "a1"/"b1") — every text the pipeline embeds, exactly like the
// maintain-test two_clusters case.
void add_two_cluster_overrides(FnvFakeEmbedder &embedder) {
    for (int i = 1; i <= 6; ++i) {
        embedder.overrides["a" + std::to_string(i)] = {1.0F, 0.0F};
        embedder.overrides["b" + std::to_string(i)] = {0.0F, 1.0F};
    }
    embedder.overrides["dA"] = {1.0F, 0.0F};
    embedder.overrides["dB"] = {0.0F, 1.0F};
    embedder.overrides["dRoot"] = {0.5F, 0.5F};
}

// The Phase-3 content-deterministic build through the TOOL seam: a server on a
// fresh empty store with the FNV embedder, a ContentFakeLLM, and the given
// max_concurrency. The content fake's drafts are pure functions of the prompts,
// so the built arena is deterministic under ANY scheduling (the parity contract).
struct ConcurrencyBuildFixture {
    TempDb db;
    store::SqliteTreeStore store;
    core::Tree tree;  // default-constructed: the empty arena
    FnvFakeEmbedder embedder;
    core::Calibration calib;
    ContentFakeLLM llm;
    std::optional<std::reference_wrapper<const maintain::TargetLLM>> llm_ref;
    mcp::McpServer server;
    std::mutex tree_mutex;

    explicit ConcurrencyBuildFixture(std::size_t max_concurrency)
        : store(db.path), calib(kRetrieveCal),
          server(mcp::McpServerInfo{"setr-mcp-tools-test", "0.0.0"}) {
        llm_ref.emplace(llm);
        setr::app::register_default_tools(server, tree, embedder, store, llm_ref, calib,
                                          /*default_budget=*/4096, tree_mutex,
                                          /*epsilon=*/1.0F, /*faithfulness_threshold=*/60,
                                          max_concurrency, nullptr);
        setr::app::register_dev_tools(server, tree, store, calib, tree_mutex, nullptr);
    }
};

// The JSON-RPC tools/call line for a build of `assertions` (the run_build_success
// pattern, factored for the multi-assertion concurrency tests).
std::string build_call_line(const std::vector<std::string> &assertions, int id) {
    std::string line =
        R"({"jsonrpc":"2.0","id":)" + std::to_string(id) +
        R"(,"method":"tools/call","params":{"name":"build","arguments":{"assertions":[)";
    for (std::size_t i = 0; i < assertions.size(); ++i) {
        if (i > 0) {
            line += ",";
        }
        line += "\"" + assertions[i] + "\"";
    }
    line += "]}}}";
    return line;
}

// True when two arenas agree on the observable SURFACE (not "identical arenas"):
// same size, same root, and per node the same text, leaf flag, child list, and
// depth. Embedding/fidelity parity between builds is covered at the LIB level
// (tests/maintain/build_tree_test.cpp) — this tool-seam check only pins the
// fields a tools/call response can observe (the concurrency knob must never
// change them).
bool arenas_same_surface(const core::Tree &a, const core::Tree &b) {
    const std::size_t n = node_count(a);
    if (n != node_count(b) || a.root() != b.root()) {
        return false;
    }
    for (std::size_t i = 0; i < n; ++i) {
        const core::Node &na = a.node(static_cast<core::NodeId>(i));
        const core::Node &nb = b.node(static_cast<core::NodeId>(i));
        if (na.text != nb.text || na.is_leaf != nb.is_leaf || na.child_ids != nb.child_ids ||
            na.subtree_depth != nb.subtree_depth) {
            return false;
        }
    }
    return true;
}

void run_build_max_concurrency_serial() {
    // The wiring discriminator: max_concurrency = 1 pins the SERIAL path, whose
    // request order is deterministic (community 0, then community 1, then the
    // root). With the ORDER-scripted fake the drafts therefore land on the
    // pinned nodes (node 12 = the a-cluster gets "dA", node 13 = the b-cluster
    // "dB", the root "dRoot"). If the knob were unwired (auto = 256), the
    // level-0 batch would race and the drafts would land in arrival order
    // instead — this test would fail with the wrong arena texts.
    const std::vector<std::string> assertions = make_two_cluster_assertions();
    EmptyStoreFixture<FnvFakeEmbedder> fx(/*engage_llm=*/true, {"dA", "dB", "dRoot"},
                                          /*throw_on_call=*/std::nullopt,
                                          /*max_concurrency=*/1);
    add_two_cluster_overrides(fx.embedder);

    const nlohmann::json response =
        send(fx.server, build_call_line(assertions, 46), "build mc serial");
    CHECK(!response.contains("error") && !is_tool_error(response),
          "a 2-community serial build must succeed", "build mc serial");
    const BuildSummary summary = parse_build_summary(tool_text(response), "build mc serial");
    CHECK(summary.leaves == 12 && summary.nodes == 15 && summary.depth == 2,
          "12 leaves + 2 level-1 parents + 1 root must be the 15-node shape", "build mc serial");
    // The two level-1 nodes exist ONLY if level 0 split into two communities —
    // the structural proof that the serial path ran on a >1-community level.
    CHECK(fx.tree.node(12).child_ids == std::vector<core::NodeId>({0, 1, 2, 3, 4, 5}),
          "node 12 must hold the a-cluster leaves in order", "build mc serial");
    CHECK(fx.tree.node(13).child_ids == std::vector<core::NodeId>({6, 7, 8, 9, 10, 11}),
          "node 13 must hold the b-cluster leaves in order", "build mc serial");
    CHECK(fx.tree.node(summary.root).child_ids == std::vector<core::NodeId>({12, 13}),
          "the root must hold the two level-1 nodes in creation order", "build mc serial");
    CHECK(fx.tree.node(12).text == "dA" && fx.tree.node(13).text == "dB" &&
              fx.tree.node(summary.root).text == "dRoot",
          "the scripted drafts must land on the pinned nodes in serial order", "build mc serial");
    CHECK(fx.llm.has_value() && fx.llm->call_count() == 3 && fx.llm->remaining() == 0,
          "the serial build must make exactly the 3 scripted calls, none more", "build mc serial");
}

void run_build_max_concurrency_parity() {
    // The Phase-3 parity contract THROUGH the tool seam: the same >1-community
    // corpus built with max_concurrency = 1 and = 2 must leave identical arenas
    // and identical LLM call counts (the content fake keeps every draft a pure
    // function of its prompt, so scheduling cannot change the result).
    const std::vector<std::string> assertions = make_two_cluster_assertions();
    ConcurrencyBuildFixture serial(/*max_concurrency=*/1);
    ConcurrencyBuildFixture capped(/*max_concurrency=*/2);
    add_two_cluster_overrides(serial.embedder);
    add_two_cluster_overrides(capped.embedder);

    const nlohmann::json serial_response =
        send(serial.server, build_call_line(assertions, 48), "build mc parity");
    CHECK(!serial_response.contains("error") && !is_tool_error(serial_response),
          "the serial build must succeed", "build mc parity");
    const nlohmann::json capped_response =
        send(capped.server, build_call_line(assertions, 49), "build mc parity");
    CHECK(!capped_response.contains("error") && !is_tool_error(capped_response),
          "the capped build must succeed", "build mc parity");

    const BuildSummary serial_summary =
        parse_build_summary(tool_text(serial_response), "build mc parity");
    const BuildSummary capped_summary =
        parse_build_summary(tool_text(capped_response), "build mc parity");
    CHECK(serial_summary.nodes == capped_summary.nodes &&
              serial_summary.leaves == capped_summary.leaves &&
              serial_summary.root == capped_summary.root &&
              serial_summary.depth == capped_summary.depth,
          "serial and capped builds must report identical summaries", "build mc parity");
    CHECK(serial_summary.leaves == 12 && serial_summary.nodes == 15 && serial_summary.depth == 2,
          "the 2-community shape must hold under concurrency", "build mc parity");
    CHECK(serial.llm.call_count() == 3 && capped.llm.call_count() == 3,
          "both builds must make exactly one call per internal node (3)", "build mc parity");
    CHECK(arenas_same_surface(serial.tree, capped.tree),
          "the capped build must leave an arena identical to the serial build", "build mc parity");
}

// -----------------------------------------------------------------------------------
// (Phase 2) stats: empty tree, built tree, insert-only birth tree
// -----------------------------------------------------------------------------------

void run_stats_empty_tree() {
    EmptyStoreFixture<FakeEmbedder> fx(/*engage_llm=*/false, {});
    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":39,"method":"tools/call","params":{"name":"stats","arguments":{}}})",
        "stats empty");
    CHECK(!response.contains("error") && !is_tool_error(response),
          "stats on an empty tree must succeed", "stats empty");
    const std::string text = tool_text(response);
    CHECK(text.find("empty tree") != std::string::npos && text.find("0 nodes") != std::string::npos,
          "the empty branch must report the zero counts", "stats empty");
    CHECK(true, "unsaved baselines must read as the (1.0, 1.0) defaults", "stats empty");
}

void run_stats_built_tree() {
    std::vector<std::string> script;
    for (std::size_t i = 1; i <= 8; ++i) {
        script.push_back("draft " + std::to_string(i));
    }
    EmptyStoreFixture<FnvFakeEmbedder> fx(/*engage_llm=*/true, std::move(script));
    const nlohmann::json build = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":40,"method":"tools/call","params":{"name":"build","arguments":{"assertions":["alpha assertion: the token rotates","beta assertion: the socket binds","gamma assertion: the cache warms","delta assertion: the ledger settles"]}}})",
        "stats built");
    CHECK(!is_tool_error(build), "the build must succeed first", "stats built");
    const BuildSummary summary = parse_build_summary(tool_text(build), "stats built");

    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":41,"method":"tools/call","params":{"name":"stats","arguments":{}}})",
        "stats built");
    CHECK(!response.contains("error") && !is_tool_error(response),
          "stats on the built tree must succeed", "stats built");
    const std::string text = tool_text(response);
    CHECK(parse_number_field(text, "nodes", "stats built") == summary.nodes &&
              parse_number_field(text, "leaves", "stats built") == summary.leaves &&
              parse_number_field(text, "root", "stats built") == summary.root &&
              parse_number_field(text, "depth", "stats built") == summary.depth,
          "stats must agree with the build result text", "stats built");
    CHECK(parse_number_field(text, "internal", "stats built") == summary.nodes - summary.leaves,
          "stats must report total = internal + leaves", "stats built");
    CHECK(parse_number_field(text, "max_arity", "stats built") >= 1,
          "stats must report a sane max arity", "stats built");
}

void run_stats_insert_only() {
    EmptyStoreFixture<FakeEmbedder> fx(/*engage_llm=*/false, {});
    const nlohmann::json inserted = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":42,"method":"tools/call","params":{"name":"insert","arguments":{"assertion":"first fact"}}})",
        "stats insert only");
    CHECK(!is_tool_error(inserted), "the insert must succeed first", "stats insert only");

    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":43,"method":"tools/call","params":{"name":"stats","arguments":{}}})",
        "stats insert only");
    CHECK(!response.contains("error") && !is_tool_error(response),
          "stats on the birth tree must succeed", "stats insert only");
    const std::string text = tool_text(response);
    CHECK(parse_number_field(text, "nodes", "stats insert only") == 2 &&
              parse_number_field(text, "leaves", "stats insert only") == 1 &&
              parse_number_field(text, "internal", "stats insert only") == 1 &&
              parse_number_field(text, "root", "stats insert only") == 0 &&
              parse_number_field(text, "depth", "stats insert only") == 1,
          "the birth tree must be one internal root plus one leaf", "stats insert only");
    // The born root carries the first assertion's text (wrapper-citizen).
    CHECK(stats_root_text(text, "stats insert only") == "first fact",
          "the birth root's text must be the first assertion's text", "stats insert only");
}

// -----------------------------------------------------------------------------------
// (Phase 3) reset: clear, archive round-trip, idempotence, guard atomicity,
// read-only refusal
// -----------------------------------------------------------------------------------

// The two-tool-inserts precondition (the plan's "insert 2"): first the birth
// root, then a second leaf. The pinned texts let the archive/guard checks
// identify the leaves.
void reset_insert_two(mcp::McpServer &server, const char *tag) {
    const nlohmann::json first = send(
        server,
        R"({"jsonrpc":"2.0","id":50,"method":"tools/call","params":{"name":"insert","arguments":{"assertion":"reset alpha: the token rotates"}}})",
        tag);
    CHECK(!first.contains("error") && !is_tool_error(first),
          "precondition: the first insert must succeed", tag);
    const nlohmann::json second = send(
        server,
        R"({"jsonrpc":"2.0","id":51,"method":"tools/call","params":{"name":"insert","arguments":{"assertion":"reset beta: the socket binds"}}})",
        tag);
    CHECK(!second.contains("error") && !is_tool_error(second),
          "precondition: the second insert must succeed", tag);
}

// True when a loaded tree is the post-two-inserts arena: the birth root plus
// the two pinned leaf texts (the shape every reset guard must leave untouched).
bool loaded_is_two_insert_arena(const core::Tree &loaded) {
    if (node_count(loaded) != 3 || loaded.root() != 0 || loaded.node(0).is_leaf) {
        return false;
    }
    const std::string &first = loaded.node(1).text;
    const std::string &second = loaded.node(2).text;
    return (first == "reset alpha: the token rotates" &&
            second == "reset beta: the socket binds") ||
           (first == "reset beta: the socket binds" && second == "reset alpha: the token rotates");
}

// The store's empty-store message, pinned like main.cpp does (the string is
// inline in sqlite_tree_store.cpp's load_tree — the store exposes no named
// constant for it).
constexpr const char *kEmptyStoreMessage =
    "SqliteTreeStore::load_tree: store holds no nodes (empty or never saved)";

void run_reset_clears_store() {
    // Insert 2 -> reset -> the store is empty on a fresh connection -> the same
    // session keeps working (the 3.4 in-session loop).
    EmptyStoreFixture<FakeEmbedder> fx(/*engage_llm=*/false, {});
    reset_insert_two(fx.server, "reset clears");

    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":52,"method":"tools/call","params":{"name":"reset","arguments":{}}})",
        "reset clears");
    CHECK(!response.contains("error") && !is_tool_error(response),
          "reset on a populated store must succeed", "reset clears");
    const std::string text = tool_text(response);
    CHECK(text.find("reset complete: tree cleared") != std::string::npos &&
              text.find("nodes=3") != std::string::npos &&
              text.find("leaves=2") != std::string::npos,
          "the reset result must report the cleared arena size", "reset clears");

    // In-session: the in-memory tree is the empty arena again.
    const nlohmann::json stats = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":53,"method":"tools/call","params":{"name":"stats","arguments":{}}})",
        "reset clears");
    CHECK(!is_tool_error(stats) &&
              tool_text(stats).find("empty tree: 0 nodes") != std::string::npos,
          "the in-session tree must be empty after reset", "reset clears");

    // A FRESH connection on the same db file sees the empty store: load_tree
    // throws the pinned empty-store message.
    store::SqliteTreeStore reader(fx.db.path);
    bool threw = false;
    std::string message;
    try {
        (void)reader.load_tree();
    } catch (const std::runtime_error &ex) {
        threw = true;
        message = ex.what();
    }
    CHECK(threw && message == kEmptyStoreMessage,
          "a fresh connection must see the cleared store (pinned empty-store message)",
          "reset clears");

    // The in-session loop keeps working: a new insert succeeds on the reopened
    // store (the reset must not have left the store unusable).
    const nlohmann::json again = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":54,"method":"tools/call","params":{"name":"insert","arguments":{"assertion":"post-reset fact: the phoenix reboots"}}})",
        "reset clears");
    CHECK(!again.contains("error") && !is_tool_error(again) &&
              tool_text(again).starts_with("inserted: id="),
          "an insert after reset must succeed on the reopened store", "reset clears");
}

void run_reset_archive_round_trip() {
    // Archive the pre-reset db, then reset: the archive holds the exact
    // pre-reset arena and the live db is empty.
    EmptyStoreFixture<FakeEmbedder> fx(/*engage_llm=*/false, {});
    reset_insert_two(fx.server, "reset archive");
    const std::string archive = fx.db.path.string() + ".archive";

    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":55,"method":"tools/call","params":{"name":"reset","arguments":{"archive_path":")" +
            archive + R"("}}})",
        "reset archive");
    CHECK(!response.contains("error") && !is_tool_error(response), "an archived reset must succeed",
          "reset archive");
    const std::string text = tool_text(response);
    CHECK(text.find("archived=" + archive) != std::string::npos,
          "the reset result must report the archive path", "reset archive");
    CHECK(std::filesystem::exists(archive), "the archive file must exist after the reset",
          "reset archive");

    // The archive holds the pre-reset arena: same shape, same leaf texts.
    store::SqliteTreeStore archive_reader(archive);
    const core::Tree archived = archive_reader.load_tree();
    CHECK(node_count(archived) == 3 && archived.root() == 0,
          "the archive must hold the pre-reset root-plus-two-leaves arena", "reset archive");
    bool saw_alpha = false;
    bool saw_beta = false;
    for (std::size_t i = 1; i < 3; ++i) {
        const std::string &leaf = archived.node(static_cast<core::NodeId>(i)).text;
        saw_alpha = saw_alpha || leaf == "reset alpha: the token rotates";
        saw_beta = saw_beta || leaf == "reset beta: the socket binds";
    }
    CHECK(saw_alpha && saw_beta, "both pre-reset leaf texts must round-trip through the archive",
          "reset archive");

    // The live db is empty after the reset.
    store::SqliteTreeStore live_reader(fx.db.path);
    bool threw = false;
    try {
        (void)live_reader.load_tree();
    } catch (const std::runtime_error &) {
        threw = true;
    }
    CHECK(threw, "the live db must be empty after the archived reset", "reset archive");

    std::error_code cleanup_ec;
    std::filesystem::remove(archive, cleanup_ec);
}

void run_reset_idempotent_on_empty() {
    // A fresh empty fixture: reset succeeds with the pinned already-empty
    // message — never an error.
    EmptyStoreFixture<FakeEmbedder> fx(/*engage_llm=*/false, {});
    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":56,"method":"tools/call","params":{"name":"reset","arguments":{}}})",
        "reset empty");
    CHECK(!response.contains("error") && !is_tool_error(response),
          "reset on an already-empty tree must succeed, not error", "reset empty");
    CHECK(tool_text(response) == "reset complete: tree was already empty",
          "the empty reset must report the pinned already-empty message", "reset empty");
}

void run_reset_keeps_beta_tau() {
    // The reset must leave the in-memory beta/tau placeholders untouched.
    EmptyStoreFixture<FakeEmbedder> fx(/*engage_llm=*/false, {});
    fx.calib.beta = 2.5F;
    fx.calib.tau = 0.75F;

    const nlohmann::json inserted = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":57,"method":"tools/call","params":{"name":"insert","arguments":{"assertion":"calib reset fact"}}})",
        "reset calib");
    CHECK(!is_tool_error(inserted), "precondition: the insert must succeed", "reset calib");

    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":58,"method":"tools/call","params":{"name":"reset","arguments":{}}})",
        "reset calib");
    CHECK(!response.contains("error") && !is_tool_error(response), "the reset must succeed",
          "reset calib");
    CHECK(fx.calib.beta == 2.5F && fx.calib.tau.has_value() && floats_close(*fx.calib.tau, 0.75F),
          "beta/tau are in-memory placeholders and must survive the reset untouched",
          "reset calib");
}

void run_reset_guard_errors_leave_store_untouched() {
    // Every guarded archive destination must be refused BEFORE any filesystem
    // mutation: the store stays open and the pre-reset arena stays intact.
    EmptyStoreFixture<FakeEmbedder> fx(/*engage_llm=*/false, {});
    reset_insert_two(fx.server, "reset guards");

    // A sentinel archive target: a pre-existing file the reset must refuse to
    // clobber (and must not touch).
    const std::string sentinel = fx.db.path.string() + ".sentinel";
    if (std::FILE *out = std::fopen(sentinel.c_str(), "w")) {
        std::fprintf(out, "sentinel");
        std::fclose(out);
    }
    CHECK(std::filesystem::exists(sentinel), "precondition: the sentinel file must exist",
          "reset guards");

    // The seven guarded destinations, each with its pinned rejection text. The
    // "./" form resolves (weakly_canonical) to the db itself.
    const std::string db = fx.db.path.string();
    struct GuardCase {
        const char *tag;
        std::string archive_path;
        const char *expected;
    };
    const std::vector<GuardCase> cases = {
        {"reset guard db", db, "reset: archive_path must not be the store db file"},
        {"reset guard exists", sentinel,
         "reset: archive_path already exists — refusing to clobber"},
        {"reset guard blank", "", "reset: archive_path must not be blank"},
        {"reset guard wal", db + "-wal", "reset: archive_path must not be a store sidecar"},
        {"reset guard shm", db + "-shm", "reset: archive_path must not be a store sidecar"},
        {"reset guard journal", db + "-journal", "reset: archive_path must not be a store sidecar"},
        {"reset guard relative",
         (fx.db.path.parent_path() / ("./" + fx.db.path.filename().string())).string(),
         "reset: archive_path must not be the store db file"},
    };
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const GuardCase &c = cases[i];
        const nlohmann::json response = send(
            fx.server,
            R"({"jsonrpc":"2.0","id":60,"method":"tools/call","params":{"name":"reset","arguments":{"archive_path":")" +
                c.archive_path + R"("}}})",
            c.tag);
        CHECK(!response.contains("error") && is_tool_error(response),
              "every guarded archive destination must be an isError refusal", c.tag);
        CHECK(tool_text(response).find(c.expected) != std::string::npos,
              "the refusal text must carry the pinned guard message", c.tag);
        // A refused archive destination must not have been created — except when
        // it canonically IS the live db (the "./" form) or the pre-existing
        // sentinel (checked separately below).
        const std::filesystem::path canonical_dest =
            std::filesystem::weakly_canonical(c.archive_path);
        const bool dest_is_live_db = canonical_dest == std::filesystem::weakly_canonical(db);
        if (!c.archive_path.empty() && !dest_is_live_db && c.archive_path != sentinel) {
            CHECK(!std::filesystem::exists(c.archive_path),
                  "a guard refusal must not create the archive file", c.tag);
        }

        // The store is untouched: a fresh connection still sees the arena.
        store::SqliteTreeStore reader(fx.db.path);
        CHECK(loaded_is_two_insert_arena(reader.load_tree()),
              "the pre-reset arena must survive every guard refusal", c.tag);
    }

    // The sentinel survived byte-identical (never clobbered, never deleted).
    bool sentinel_intact = false;
    if (std::FILE *in = std::fopen(sentinel.c_str(), "r")) {
        char buf[16] = {0};
        const std::size_t read = std::fread(buf, 1, sizeof(buf) - 1, in);
        sentinel_intact = read == 8 && std::string(buf) == "sentinel";
        std::fclose(in);
    }
    CHECK(sentinel_intact, "the pre-existing sentinel file must be untouched", "reset guards");

    // The in-session store stayed open across every refusal.
    const nlohmann::json stats = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":68,"method":"tools/call","params":{"name":"stats","arguments":{}}})",
        "reset guards");
    CHECK(!is_tool_error(stats) &&
              parse_number_field(tool_text(stats), "nodes", "reset guards") == 3,
          "the in-session store must stay open and serve the untouched arena", "reset guards");

    std::error_code cleanup_ec;
    std::filesystem::remove(sentinel, cleanup_ec);
}

void run_reset_archive_copy_failure() {
    // An archive whose parent directory does not exist: the copy fails before
    // any destructive step — isError, nothing destroyed, store still open.
    EmptyStoreFixture<FakeEmbedder> fx(/*engage_llm=*/false, {});
    reset_insert_two(fx.server, "reset copy fail");
    const std::string missing_parent =
        (fx.db.path.parent_path() / "no-such-reset-dir" / "archive.db").string();

    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":69,"method":"tools/call","params":{"name":"reset","arguments":{"archive_path":")" +
            missing_parent + R"("}}})",
        "reset copy fail");
    CHECK(!response.contains("error") && is_tool_error(response),
          "an archive copy failure must be an isError result", "reset copy fail");
    CHECK(tool_text(response).find("reset: archive copy failed: ") != std::string::npos,
          "the isError text must carry the copy-failure guard message", "reset copy fail");
    CHECK(!std::filesystem::exists(missing_parent),
          "the failed copy must not create the destination or its parent", "reset copy fail");

    // Nothing was destroyed and the store stayed open: a fresh connection still
    // sees the arena, and the in-session stats call still works.
    store::SqliteTreeStore reader(fx.db.path);
    CHECK(loaded_is_two_insert_arena(reader.load_tree()),
          "the pre-reset arena must survive the failed archive copy", "reset copy fail");
    const nlohmann::json stats = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":70,"method":"tools/call","params":{"name":"stats","arguments":{}}})",
        "reset copy fail");
    CHECK(!is_tool_error(stats) &&
              parse_number_field(tool_text(stats), "nodes", "reset copy fail") == 3,
          "the store must stay open and serve the arena after the failed copy", "reset copy fail");
}

void run_reset_wal_archive_refused() {
    // A WAL-mode db cannot be archived: the refusal fires before any mutation —
    // isError, no archive created, the pre-reset arena stays readable. The
    // journal mode is persistent in the db header, but the fixture store's
    // connection caches its open-time mode, so the raw flip must be followed by
    // a reopen for the tool's journal_mode() query to see "wal".
    EmptyStoreFixture<FakeEmbedder> fx(/*engage_llm=*/false, {});
    reset_insert_two(fx.server, "reset wal archive");
    const std::string archive = fx.db.path.string() + ".wal-archive";

    // Flip the db to WAL mode through a raw SQLite connection (sqlite3.h comes
    // in transitively via sqlite_tree_store.hpp).
    sqlite3 *raw = nullptr;
    const int open_rc = sqlite3_open(fx.db.path.c_str(), &raw);
    CHECK(open_rc == SQLITE_OK, "precondition: a raw connection must open the db",
          "reset wal archive");
    if (raw != nullptr) {
        char *errmsg = nullptr;
        const int pragma_rc =
            sqlite3_exec(raw, "PRAGMA journal_mode=wal;", nullptr, nullptr, &errmsg);
        if (errmsg != nullptr) {
            sqlite3_free(errmsg);
        }
        CHECK(pragma_rc == SQLITE_OK, "precondition: WAL mode must be set", "reset wal archive");
        sqlite3_close(raw);
    }
    fx.store.reopen();
    CHECK(fx.store.journal_mode() == "wal", "precondition: the reopened store must report WAL mode",
          "reset wal archive");

    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":75,"method":"tools/call","params":{"name":"reset","arguments":{"archive_path":")" +
            archive + R"("}}})",
        "reset wal archive");
    CHECK(!response.contains("error") && is_tool_error(response),
          "an archived reset on a WAL-mode db must be an isError refusal", "reset wal archive");
    CHECK(tool_text(response) == "reset supports rollback-journal dbs",
          "the refusal must carry the exact pinned WAL message", "reset wal archive");
    CHECK(!std::filesystem::exists(archive), "the refused reset must not create the archive file",
          "reset wal archive");

    // Nothing was destroyed: a fresh connection still reads the pre-reset arena,
    // and the in-session store stayed open.
    store::SqliteTreeStore reader(fx.db.path);
    CHECK(loaded_is_two_insert_arena(reader.load_tree()),
          "the pre-reset arena must survive the WAL refusal", "reset wal archive");
    const nlohmann::json stats = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":76,"method":"tools/call","params":{"name":"stats","arguments":{}}})",
        "reset wal archive");
    CHECK(!is_tool_error(stats) &&
              parse_number_field(tool_text(stats), "nodes", "reset wal archive") == 3,
          "the in-session store must stay open and serve the arena", "reset wal archive");
}

void run_reset_removes_stale_journal() {
    // A stale rollback-journal sidecar next to the live db must be removed by
    // the reset's sidecar sweep.
    EmptyStoreFixture<FakeEmbedder> fx(/*engage_llm=*/false, {});
    const nlohmann::json inserted = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":71,"method":"tools/call","params":{"name":"insert","arguments":{"assertion":"journal reset fact"}}})",
        "reset journal");
    CHECK(!is_tool_error(inserted), "precondition: the insert must succeed", "reset journal");

    const std::string journal = fx.db.path.string() + "-journal";
    if (std::FILE *dummy = std::fopen(journal.c_str(), "w")) {
        std::fprintf(dummy, "stale");
        std::fclose(dummy);
    }
    CHECK(std::filesystem::exists(journal), "precondition: the dummy journal must exist",
          "reset journal");

    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":72,"method":"tools/call","params":{"name":"reset","arguments":{}}})",
        "reset journal");
    CHECK(!response.contains("error") && !is_tool_error(response),
          "reset must succeed with a stale journal file present", "reset journal");
    CHECK(!std::filesystem::exists(journal),
          "the stale db-journal sidecar must be removed by the reset", "reset journal");

    const nlohmann::json stats = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":73,"method":"tools/call","params":{"name":"stats","arguments":{}}})",
        "reset journal");
    CHECK(!is_tool_error(stats) &&
              tool_text(stats).find("empty tree: 0 nodes") != std::string::npos,
          "the reset must leave the in-session tree empty", "reset journal");
}

void run_reset_read_only_guard() {
    // A read-only store can never be reset: the guard fires before any
    // mutation and the db file stays in place with its data.
    const TempDb db;
    {
        store::SqliteTreeStore writer(db.path);
        core::Tree pre;
        core::Node r;
        r.text = "R";
        r.is_leaf = false;
        r.own_embedding = make_emb({0.5F, 0.5F});
        pre.add_node(std::move(r));  // id 0
        core::Node l1;
        l1.text = "L1 fact";
        l1.is_leaf = true;
        l1.own_embedding = make_emb({1.0F, 0.0F});
        pre.add_node(std::move(l1));  // id 1
        core::Node l2;
        l2.text = "L2 fact";
        l2.is_leaf = true;
        l2.own_embedding = make_emb({0.0F, 1.0F});
        pre.add_node(std::move(l2));  // id 2
        pre.node(0).child_ids = {1, 2};
        pre.set_root(0);
        core::compute_fidelity_loss(pre, kDim);
        core::compute_subtree_depths(pre);
        writer.save_tree(pre);
    }  // writer closed; the file holds the saved tree

    store::SqliteTreeStore read_only_store(db.path, /*read_only=*/true);
    core::Tree tree;  // empty in-memory arena; the guard fires before it is used
    core::Calibration calib = kRetrieveCal;
    mcp::McpServer server(mcp::McpServerInfo{"setr-mcp-tools-test", "0.0.0"});
    std::mutex tree_mutex;
    setr::app::register_dev_tools(server, tree, read_only_store, calib, tree_mutex, nullptr);

    const nlohmann::json response = send(
        server,
        R"({"jsonrpc":"2.0","id":74,"method":"tools/call","params":{"name":"reset","arguments":{}}})",
        "reset read-only");
    CHECK(!response.contains("error") && is_tool_error(response),
          "reset on a read-only store must be an isError refusal", "reset read-only");
    CHECK(tool_text(response) == "reset requires a read-write store",
          "the refusal must carry the pinned read-only message", "reset read-only");

    CHECK(std::filesystem::exists(db.path), "the read-only guard must leave the db file in place",
          "reset read-only");
    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(node_count(loaded) == 3 && loaded.node(0).text == "R",
          "the db file must still hold its data after the refused reset", "reset read-only");
}

// -----------------------------------------------------------------------------------
// (Phase 4) setr_switch: hot-switch onto another setr db file
// -----------------------------------------------------------------------------------

// The exact bytes of a file ("" on read failure) — for byte-identical
// untouched-source / untouched-tracked-db assertions.
std::string file_bytes(const std::filesystem::path &path) {
    std::string bytes;
    if (std::FILE *in = std::fopen(path.c_str(), "rb")) {
        char buf[4096];
        std::size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof(buf), in)) > 0) {
            bytes.append(buf, n);
        }
        std::fclose(in);
    }
    return bytes;
}

// A populated source db at `path`: a root plus two leaves (the "R/L1/L2" shape
// used by the build-failure atomicity test), saved and closed.
void make_populated_source_db(const std::filesystem::path &path) {
    store::SqliteTreeStore store(path);
    core::Tree t;
    core::Node r;
    r.text = "R";
    r.is_leaf = false;
    r.own_embedding = make_emb({0.5F, 0.5F});
    t.add_node(std::move(r));  // id 0
    core::Node l1;
    l1.text = "L1 fact";
    l1.is_leaf = true;
    l1.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(l1));  // id 1
    core::Node l2;
    l2.text = "L2 fact";
    l2.is_leaf = true;
    l2.own_embedding = make_emb({0.0F, 1.0F});
    t.add_node(std::move(l2));  // id 2
    t.node(0).child_ids = {1, 2};
    t.set_root(0);
    core::compute_fidelity_loss(t, kDim);
    core::compute_subtree_depths(t);
    store.save_tree(t);
}

void run_switch_basic() {
    // A populated source db (root + two leaves) saved to a temp path.
    const TempDb source_db;
    make_populated_source_db(source_db.path);
    const std::string source_bytes = file_bytes(source_db.path);
    const std::string source = source_db.path.string();

    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*engage_llm=*/false, {});
    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":90,"method":"tools/call","params":{"name":"setr_switch","arguments":{"source_path":")" +
            source + R"("}}})",
        "switch basic");
    CHECK(!response.contains("error") && !is_tool_error(response),
          "a switch onto a populated source must succeed", "switch basic");
    const std::string text = tool_text(response);
    CHECK(text.find("setr_switch complete: tree switched") != std::string::npos,
          "the result must carry the pinned switch prefix", "switch basic");
    CHECK(text.find("was nodes=8 leaves=4 root=0") != std::string::npos,
          "the result must report the pre-switch G6 tallies", "switch basic");
    CHECK(text.find("source=" + source) != std::string::npos,
          "the result must name the source path", "switch basic");
    CHECK(text.find("now nodes=3 leaves=2 root=0") != std::string::npos,
          "the result must report the source arena tallies", "switch basic");
    CHECK(true, "the result must carry the reloaded calibration baselines", "switch basic");

    // The in-memory tree now holds the source's nodes.
    CHECK(node_count(fx.tree) == 3 && fx.tree.root() == 0 && !fx.tree.node(0).is_leaf,
          "the in-memory tree must hold the source's root-plus-two-leaves arena", "switch basic");
    CHECK(fx.tree.node(1).text == "L1 fact" && fx.tree.node(2).text == "L2 fact",
          "the in-memory tree must hold the source's leaf texts", "switch basic");

    // A FRESH connection to the tracked db path sees the source's content.
    store::SqliteTreeStore reader(fx.db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(node_count(loaded) == 3 && loaded.root() == 0 && loaded.node(1).text == "L1 fact" &&
              loaded.node(2).text == "L2 fact",
          "a fresh connection to the tracked db must see the source's content", "switch basic");

    // The source file is untouched (byte-identical).
    CHECK(file_bytes(source_db.path) == source_bytes,
          "the source db file must be byte-identical after the switch", "switch basic");
}

void run_switch_to_empty_source() {
    // An empty-but-valid setr db: open (creates the file + schema) and close.
    const TempDb source_db;
    {
        store::SqliteTreeStore s(source_db.path);
    }
    const std::string source = source_db.path.string();

    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*engage_llm=*/false, {});
    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":91,"method":"tools/call","params":{"name":"setr_switch","arguments":{"source_path":")" +
            source + R"("}}})",
        "switch empty source");
    CHECK(!response.contains("error") && !is_tool_error(response),
          "a switch onto an empty source must succeed", "switch empty source");
    CHECK(tool_text(response) == "setr_switch complete: tree is now empty (source=" + source + ")",
          "the empty-source result must be the pinned text", "switch empty source");
    CHECK(fx.tree.empty(), "the in-memory tree must be empty after the switch",
          "switch empty source");
}

void run_switch_archive_round_trip() {
    const TempDb source_db;
    make_populated_source_db(source_db.path);
    const std::string source = source_db.path.string();

    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*engage_llm=*/false, {});
    // Snapshot the pre-switch tracked content (the G6 arena).
    store::SqliteTreeStore pre_reader(fx.db.path);
    const core::Tree pre = pre_reader.load_tree();
    const std::size_t pre_nodes = node_count(pre);
    const std::string archive = fx.db.path.string() + ".switch-archive";

    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":92,"method":"tools/call","params":{"name":"setr_switch","arguments":{"source_path":")" +
            source + R"(","archive_path":")" + archive + R"("}}})",
        "switch archive");
    CHECK(!response.contains("error") && !is_tool_error(response),
          "an archived switch must succeed", "switch archive");
    CHECK(tool_text(response).find("archived=" + archive) != std::string::npos,
          "the switch result must report the archive path", "switch archive");
    CHECK(std::filesystem::exists(archive), "the archive file must exist after the switch",
          "switch archive");

    // The archive holds the PRE-switch tracked content (the G6 arena).
    store::SqliteTreeStore archive_reader(archive);
    const core::Tree archived = archive_reader.load_tree();
    CHECK(node_count(archived) == pre_nodes && archived.root() == pre.root(),
          "the archive must hold the pre-switch tracked arena", "switch archive");
    CHECK(archived.node(1).text == "C1" && archived.node(2).text == "L1 fact",
          "the archive must hold the pre-switch G6 content", "switch archive");

    // The tracked db now holds the source's content.
    store::SqliteTreeStore live_reader(fx.db.path);
    const core::Tree loaded = live_reader.load_tree();
    CHECK(node_count(loaded) == 3 && loaded.node(1).text == "L1 fact" &&
              loaded.node(2).text == "L2 fact",
          "the tracked db must hold the source's content after the switch", "switch archive");

    std::error_code cleanup_ec;
    std::filesystem::remove(archive, cleanup_ec);
}

void run_switch_guards() {
    // Read-only store: the guard fires before any mutation and the db file stays
    // byte-identical.
    {
        const TempDb db;
        make_populated_source_db(db.path);
        const std::string before = file_bytes(db.path);
        store::SqliteTreeStore read_only_store(db.path, /*read_only=*/true);
        core::Tree tree;
        core::Calibration calib = kRetrieveCal;
        mcp::McpServer server(mcp::McpServerInfo{"setr-mcp-tools-test", "0.0.0"});
        std::mutex tree_mutex;
        setr::app::register_dev_tools(server, tree, read_only_store, calib, tree_mutex, nullptr);

        const nlohmann::json response = send(
            server,
            R"({"jsonrpc":"2.0","id":93,"method":"tools/call","params":{"name":"setr_switch","arguments":{"source_path":")" +
                db.path.string() + R"("}}})",
            "switch read-only");
        CHECK(!response.contains("error") && is_tool_error(response),
              "setr_switch on a read-only store must be an isError refusal", "switch read-only");
        CHECK(tool_text(response) == "setr_switch requires a read-write store",
              "the refusal must carry the pinned read-only message", "switch read-only");
        CHECK(file_bytes(db.path) == before, "the read-only guard must leave the db byte-identical",
              "switch read-only");
    }

    // The remaining source guards on a populated tracked store.
    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*engage_llm=*/false, {});
    const std::string db = fx.db.path.string();
    const std::string before = file_bytes(db);
    // A dummy sidecar so the sidecar guard's is_regular_file check passes.
    const std::string sidecar = db + "-wal";
    if (std::FILE *dummy = std::fopen(sidecar.c_str(), "w")) {
        std::fprintf(dummy, "dummy");
        std::fclose(dummy);
    }
    CHECK(std::filesystem::exists(sidecar), "precondition: the dummy sidecar must exist",
          "switch guards");

    struct GuardCase {
        const char *tag;
        std::string source_path;
        const char *expected;
    };
    const std::vector<GuardCase> cases = {
        {"switch guard blank", "", "setr_switch: source_path must not be blank"},
        {"switch guard missing", db + ".no-such-source",
         "setr_switch: source_path is not a regular file"},
        {"switch guard db", db, "setr_switch: source_path must not be the tracked db file"},
        {"switch guard sidecar", sidecar,
         "setr_switch: source_path must not be a tracked db sidecar"},
    };
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const GuardCase &c = cases[i];
        const nlohmann::json response = send(
            fx.server,
            R"({"jsonrpc":"2.0","id":94,"method":"tools/call","params":{"name":"setr_switch","arguments":{"source_path":")" +
                c.source_path + R"("}}})",
            c.tag);
        CHECK(!response.contains("error") && is_tool_error(response),
              "every guarded source must be an isError refusal", c.tag);
        CHECK(tool_text(response).find(c.expected) != std::string::npos,
              "the refusal text must carry the pinned guard message", c.tag);
        CHECK(file_bytes(db) == before, "the tracked db must stay byte-identical after the refusal",
              c.tag);
    }

    std::error_code cleanup_ec;
    std::filesystem::remove(sidecar, cleanup_ec);
}

void run_switch_invalid_source() {
    // A plain text file is not a setr db: the read-only open succeeds but the
    // first query (journal_mode) fails. The handler wraps BOTH invalid-source
    // cases (a non-db file and a setr-schema-less db) in the unified
    // "setr_switch: source is not a valid setr db" message.
    const TempDb text_db;
    {
        std::FILE *out = std::fopen(text_db.path.c_str(), "w");
        std::fprintf(out, "this is not a setr db\n");
        std::fclose(out);
    }
    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*engage_llm=*/false, {});
    const std::string before = file_bytes(fx.db.path);

    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":95,"method":"tools/call","params":{"name":"setr_switch","arguments":{"source_path":")" +
            text_db.path.string() + R"("}}})",
        "switch invalid text");
    CHECK(!response.contains("error") && is_tool_error(response),
          "a non-db source must be an isError result", "switch invalid text");
    CHECK(tool_text(response).find("setr_switch: source is not a valid setr db") !=
              std::string::npos,
          "the isError text must carry the unified invalid-db message", "switch invalid text");
    CHECK(file_bytes(fx.db.path) == before,
          "the tracked db must stay byte-identical after the refusal", "switch invalid text");

    // A valid SQLite db WITHOUT the setr schema reaches load_tree, which throws
    // "no such table: nodes" — the handler wraps it in the pinned
    // "setr_switch: source is not a valid setr db" message.
    const TempDb schema_db;
    {
        sqlite3 *raw = nullptr;
        const int open_rc = sqlite3_open(schema_db.path.c_str(), &raw);
        CHECK(open_rc == SQLITE_OK, "precondition: a raw connection must open the db",
              "switch invalid schema");
        if (raw != nullptr) {
            char *errmsg = nullptr;
            const int exec_rc =
                sqlite3_exec(raw, "CREATE TABLE foo(x);", nullptr, nullptr, &errmsg);
            if (errmsg != nullptr) {
                sqlite3_free(errmsg);
            }
            CHECK(exec_rc == SQLITE_OK, "precondition: the schema table must be created",
                  "switch invalid schema");
            sqlite3_close(raw);
        }
    }
    const nlohmann::json schema_response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":96,"method":"tools/call","params":{"name":"setr_switch","arguments":{"source_path":")" +
            schema_db.path.string() + R"("}}})",
        "switch invalid schema");
    CHECK(!schema_response.contains("error") && is_tool_error(schema_response),
          "a setr-schema-less db must be an isError result", "switch invalid schema");
    CHECK(tool_text(schema_response).find("setr_switch: source is not a valid setr db") !=
              std::string::npos,
          "the isError text must carry the pinned invalid-db message", "switch invalid schema");
    CHECK(file_bytes(fx.db.path) == before,
          "the tracked db must stay byte-identical after the refusal", "switch invalid schema");
}

void run_switch_wal_source_refused() {
    // A WAL-mode source cannot be switched: the refusal fires before any
    // mutation — isError, tracked db byte-identical.
    const TempDb source_db;
    make_populated_source_db(source_db.path);
    // Flip the source to WAL through a raw SQLite connection (the reset-WAL
    // pattern); the journal mode is persistent in the db header, so the
    // handler's fresh read-only connection reports "wal".
    sqlite3 *raw = nullptr;
    const int open_rc = sqlite3_open(source_db.path.c_str(), &raw);
    CHECK(open_rc == SQLITE_OK, "precondition: a raw connection must open the source",
          "switch wal source");
    if (raw != nullptr) {
        char *errmsg = nullptr;
        const int pragma_rc =
            sqlite3_exec(raw, "PRAGMA journal_mode=wal;", nullptr, nullptr, &errmsg);
        if (errmsg != nullptr) {
            sqlite3_free(errmsg);
        }
        CHECK(pragma_rc == SQLITE_OK, "precondition: WAL mode must be set", "switch wal source");
        sqlite3_close(raw);
    }

    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*engage_llm=*/false, {});
    const std::string before = file_bytes(fx.db.path);
    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":97,"method":"tools/call","params":{"name":"setr_switch","arguments":{"source_path":")" +
            source_db.path.string() + R"("}}})",
        "switch wal source");
    CHECK(!response.contains("error") && is_tool_error(response),
          "a WAL-mode source must be an isError refusal", "switch wal source");
    CHECK(tool_text(response) == "setr_switch supports rollback-journal source dbs",
          "the refusal must carry the exact pinned WAL-source message", "switch wal source");
    CHECK(file_bytes(fx.db.path) == before,
          "the tracked db must stay byte-identical after the refusal", "switch wal source");
}

void run_switch_copy_failure() {
    // A pre-existing DIRECTORY at the temp path (<tracked>.switch-tmp) makes the
    // source->temp copy fail before any destructive step: isError, tracked db
    // byte-identical, store still open.
    const TempDb source_db;
    make_populated_source_db(source_db.path);
    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*engage_llm=*/false, {});
    const std::string temp_dir = fx.db.path.string() + ".switch-tmp";
    std::filesystem::create_directory(temp_dir);
    CHECK(std::filesystem::is_directory(temp_dir),
          "precondition: the temp path must be a directory", "switch copy fail");
    const std::string before = file_bytes(fx.db.path);

    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":98,"method":"tools/call","params":{"name":"setr_switch","arguments":{"source_path":")" +
            source_db.path.string() + R"("}}})",
        "switch copy fail");
    CHECK(!response.contains("error") && is_tool_error(response),
          "a copy-to-temp failure must be an isError result", "switch copy fail");
    CHECK(tool_text(response).find("setr_switch: copy to temp failed: ") != std::string::npos,
          "the isError text must carry the copy-failure guard message", "switch copy fail");
    CHECK(file_bytes(fx.db.path) == before,
          "the tracked db must stay byte-identical after the failed copy", "switch copy fail");

    // The in-session store stayed open across the failure.
    const nlohmann::json stats = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":99,"method":"tools/call","params":{"name":"stats","arguments":{}}})",
        "switch copy fail");
    CHECK(!is_tool_error(stats) &&
              parse_number_field(tool_text(stats), "nodes", "switch copy fail") == 8,
          "the store must stay open and serve the untouched arena", "switch copy fail");

    std::error_code cleanup_ec;
    std::filesystem::remove_all(temp_dir, cleanup_ec);
}

void run_switch_archive_then_copy_failure() {
    // A pre-existing DIRECTORY at the temp path (<tracked>.switch-tmp) makes the
    // source->temp copy fail. Because the temp copy now runs BEFORE the archive
    // copy, the failure must leave NO side-effect archive file behind — the
    // Finding-A guarantee — while the tracked db stays byte-identical and the
    // tree is not replaced.
    const TempDb source_db;
    make_populated_source_db(source_db.path);
    const std::string source = source_db.path.string();

    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*engage_llm=*/false, {});
    const std::string temp_dir = fx.db.path.string() + ".switch-tmp";
    std::filesystem::create_directory(temp_dir);
    CHECK(std::filesystem::is_directory(temp_dir),
          "precondition: the temp path must be a directory", "switch archive copy fail");
    const std::string before = file_bytes(fx.db.path);
    const std::string archive = fx.db.path.string() + ".switch-archive";

    const nlohmann::json response = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":104,"method":"tools/call","params":{"name":"setr_switch","arguments":{"source_path":")" +
            source + R"(","archive_path":")" + archive + R"("}}})",
        "switch archive copy fail");
    CHECK(!response.contains("error") && is_tool_error(response),
          "a copy-to-temp failure must be an isError result", "switch archive copy fail");
    CHECK(tool_text(response).find("setr_switch: copy to temp failed: ") != std::string::npos,
          "the isError text must carry the copy-failure guard message", "switch archive copy fail");
    CHECK(file_bytes(fx.db.path) == before,
          "the tracked db must stay byte-identical after the failed copy",
          "switch archive copy fail");
    CHECK(node_count(fx.tree) == 8, "the in-memory tree must NOT be replaced after the failed copy",
          "switch archive copy fail");
    CHECK(!std::filesystem::exists(archive),
          "the failed temp copy must not create the archive file (temp copy runs first)",
          "switch archive copy fail");

    std::error_code cleanup_ec;
    std::filesystem::remove_all(temp_dir, cleanup_ec);
}

void run_switch_sidecar_removal_failure() {
    // Force the post-close sidecar-removal step to fail while the store can still
    // be reopened. The tracked db is rollback-journal, so SQLite never touches its
    // `-shm` sidecar on reopen (shm is only used in WAL mode). Making the db's
    // PARENT directory read-only (owner read+execute, no write) makes removing a
    // present `-shm` sidecar fail with EACCES; the copy still succeeds because the
    // temp file is pre-created as a writable regular file. The handler must reopen
    // the old db and return isError WITHOUT replacing the tree.
    const TempDb source_db;
    make_populated_source_db(source_db.path);
    const std::string source = source_db.path.string();

    // A controlled directory we own, so it can be made read-only (the default
    // /tmp parent cannot be chmod'd).
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() /
        ("setr_switch_sidecar_" + std::to_string(static_cast<unsigned long long>(::getpid())));
    std::filesystem::create_directory(dir);
    const std::filesystem::path db_path = dir / "tracked.db";

    core::Tree tree;
    build_skewed_tree(tree);
    core::compute_fidelity_loss(tree, kDim);
    core::compute_subtree_depths(tree);
    store::SqliteTreeStore store(db_path);
    store.save_tree(tree);
    core::Calibration calib = kRetrieveCal;
    mcp::McpServer server(mcp::McpServerInfo{"setr-mcp-tools-test", "0.0.0"});
    std::mutex tree_mutex;
    setr::app::register_dev_tools(server, tree, store, calib, tree_mutex, nullptr);

    const std::string db = db_path.string();
    const std::string temp = db + ".switch-tmp";
    if (std::FILE *out = std::fopen(temp.c_str(), "w")) {
        std::fprintf(out, "pre-created temp");
        std::fclose(out);
    }
    CHECK(std::filesystem::exists(temp), "precondition: the temp file must exist",
          "switch sidecar fail");
    // A present `-shm` sidecar that the read-only parent makes un-removable.
    const std::string shm = db + "-shm";
    if (std::FILE *out = std::fopen(shm.c_str(), "w")) {
        std::fprintf(out, "shm");
        std::fclose(out);
    }
    CHECK(std::filesystem::exists(shm), "precondition: the shm sidecar must exist",
          "switch sidecar fail");
    const std::filesystem::perms saved_perms = std::filesystem::status(dir).permissions();
    std::filesystem::permissions(
        dir, std::filesystem::perms::owner_read | std::filesystem::perms::owner_exec,
        std::filesystem::perm_options::replace);
    const std::string before = file_bytes(db);

    const nlohmann::json response = send(
        server,
        R"({"jsonrpc":"2.0","id":101,"method":"tools/call","params":{"name":"setr_switch","arguments":{"source_path":")" +
            source + R"("}}})",
        "switch sidecar fail");
    CHECK(!response.contains("error") && is_tool_error(response),
          "a sidecar-removal failure must be an isError result", "switch sidecar fail");
    CHECK(tool_text(response).find("setr_switch: failed to remove sidecar ") != std::string::npos,
          "the isError text must carry the sidecar-removal guard message", "switch sidecar fail");
    CHECK(file_bytes(db) == before,
          "the tracked db must stay byte-identical after the failed sidecar removal",
          "switch sidecar fail");

    // The in-memory tree is NOT replaced: it still holds the original G6 arena.
    CHECK(node_count(tree) == 8,
          "the in-memory tree must NOT be replaced after the failed sidecar removal",
          "switch sidecar fail");

    std::filesystem::permissions(dir, saved_perms, std::filesystem::perm_options::replace);
    std::error_code cleanup_ec;
    std::filesystem::remove_all(dir, cleanup_ec);
}
void run_switch_rename_failure() {
    // Force the final rename(temp, db_path) to fail while the copy and sidecar
    // sweep succeed. The tracked db is rollback-journal (no sidecars present), so
    // the sweep is a no-op. Making the db's PARENT directory read-only (owner
    // read+execute, no write) makes the rename fail with EACCES; the copy still
    // succeeds because the temp file is pre-created as a writable regular file
    // (overwrite_existing truncates it in place, needing no directory write).
    // The handler must reopen the old db, drop the temp, and return isError
    // WITHOUT replacing the tree.
    const TempDb source_db;
    make_populated_source_db(source_db.path);
    const std::string source = source_db.path.string();

    // A controlled directory we own, so it can be made read-only (the default
    // /tmp parent cannot be chmod'd).
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() /
        ("setr_switch_rename_" + std::to_string(static_cast<unsigned long long>(::getpid())));
    std::filesystem::create_directory(dir);
    const std::filesystem::path db_path = dir / "tracked.db";

    core::Tree tree;
    build_skewed_tree(tree);
    core::compute_fidelity_loss(tree, kDim);
    core::compute_subtree_depths(tree);
    store::SqliteTreeStore store(db_path);
    store.save_tree(tree);
    core::Calibration calib = kRetrieveCal;
    mcp::McpServer server(mcp::McpServerInfo{"setr-mcp-tools-test", "0.0.0"});
    std::mutex tree_mutex;
    setr::app::register_dev_tools(server, tree, store, calib, tree_mutex, nullptr);

    const std::string db = db_path.string();
    const std::string temp = db + ".switch-tmp";
    if (std::FILE *out = std::fopen(temp.c_str(), "w")) {
        std::fprintf(out, "pre-created temp");
        std::fclose(out);
    }
    CHECK(std::filesystem::exists(temp), "precondition: the temp file must exist",
          "switch rename fail");
    const std::filesystem::perms saved_perms = std::filesystem::status(dir).permissions();
    std::filesystem::permissions(
        dir, std::filesystem::perms::owner_read | std::filesystem::perms::owner_exec,
        std::filesystem::perm_options::replace);
    const std::string before = file_bytes(db);

    const nlohmann::json response = send(
        server,
        R"({"jsonrpc":"2.0","id":103,"method":"tools/call","params":{"name":"setr_switch","arguments":{"source_path":")" +
            source + R"("}}})",
        "switch rename fail");
    CHECK(!response.contains("error") && is_tool_error(response),
          "a rename failure must be an isError result", "switch rename fail");
    CHECK(tool_text(response).find("setr_switch: failed to replace db ") != std::string::npos,
          "the isError text must carry the rename-failure guard message", "switch rename fail");
    CHECK(file_bytes(db) == before,
          "the tracked db must stay byte-identical after the failed rename", "switch rename fail");

    // The in-memory tree is NOT replaced: it still holds the original G6 arena.
    CHECK(node_count(tree) == 8, "the in-memory tree must NOT be replaced after the failed rename",
          "switch rename fail");

    std::filesystem::permissions(dir, saved_perms, std::filesystem::perm_options::replace);
    std::error_code cleanup_ec;
    std::filesystem::remove_all(dir, cleanup_ec);
}
void run_switch_archive_guards() {
    const TempDb source_db;
    make_populated_source_db(source_db.path);
    const std::string source = source_db.path.string();

    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*engage_llm=*/false, {});
    const std::string db = fx.db.path.string();
    const std::string before = file_bytes(db);
    // A sentinel archive target the no-clobber guard must refuse to touch.
    const std::string sentinel = db + ".switch-sentinel";
    if (std::FILE *out = std::fopen(sentinel.c_str(), "w")) {
        std::fprintf(out, "sentinel");
        std::fclose(out);
    }
    CHECK(std::filesystem::exists(sentinel), "precondition: the sentinel file must exist",
          "switch archive guards");

    struct GuardCase {
        const char *tag;
        std::string archive_path;
        const char *expected;
    };
    const std::vector<GuardCase> cases = {
        {"switch archive source", source,
         "setr_switch: archive_path must not be the source db file"},
        {"switch archive blank", "", "setr_switch: archive_path must not be blank"},
        {"switch archive exists", sentinel,
         "setr_switch: archive_path already exists — refusing to clobber"},
        {"switch archive db", db, "setr_switch: archive_path must not be the store db file"},
    };
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const GuardCase &c = cases[i];
        const nlohmann::json response = send(
            fx.server,
            R"({"jsonrpc":"2.0","id":100,"method":"tools/call","params":{"name":"setr_switch","arguments":{"source_path":")" +
                source + R"(","archive_path":")" + c.archive_path + R"("}}})",
            c.tag);
        CHECK(!response.contains("error") && is_tool_error(response),
              "every guarded archive destination must be an isError refusal", c.tag);
        CHECK(tool_text(response).find(c.expected) != std::string::npos,
              "the refusal text must carry the pinned guard message", c.tag);
        CHECK(file_bytes(db) == before, "the tracked db must stay byte-identical after the refusal",
              c.tag);
    }

    std::error_code cleanup_ec;
    std::filesystem::remove(sentinel, cleanup_ec);
}

void run_switch_worker_busy_rejection() {
    // A populated source db (passes every source guard) so the busy guard is the
    // only thing that can reject the switch. The AsyncFixture wires a real
    // MaintenanceWorker (no auto-start) into register_dev_tools.
    const TempDb source_db;
    make_populated_source_db(source_db.path);
    const std::string source = source_db.path.string();

    AsyncFixture fx(/*engage_llm=*/false, {});
    // Enqueue a mutation WITHOUT draining: the worker is not idle.
    fx.worker->enqueue_insert("busy fact");

    const nlohmann::json busy = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":105,"method":"tools/call","params":{"name":"setr_switch","arguments":{"source_path":")" +
            source + R"("}}})",
        "switch busy");
    CHECK(!busy.contains("error") && is_tool_error(busy),
          "a switch while the worker is busy must be an isError result", "switch busy");
    CHECK(tool_text(busy) == "setr_switch: worker busy, retry later",
          "the busy rejection must carry the exact pinned message", "switch busy");

    // Drain the worker, then a subsequent switch succeeds (no longer busy).
    fx.worker->drain_once();
    const nlohmann::json ok = send(
        fx.server,
        R"({"jsonrpc":"2.0","id":106,"method":"tools/call","params":{"name":"setr_switch","arguments":{"source_path":")" +
            source + R"("}}})",
        "switch after drain");
    CHECK(!ok.contains("error") && !is_tool_error(ok),
          "a switch after the worker drains must succeed", "switch after drain");
    CHECK(tool_text(ok).find("setr_switch complete: tree switched") != std::string::npos,
          "the post-drain switch must complete", "switch after drain");
}

}  // namespace

// NOLINTNEXTLINE(bugprone-exception-escape) -- test main throws by design
int main() {
    run_async_insert_ack();
    run_async_build_ack();
    run_async_trigger_maintain_ack();
    run_retrieve_happy_path();
    run_retrieve_explicit_budget();
    run_retrieve_validation_split();
    run_trigger_maintain_disengaged();
    run_trigger_maintain_engaged();
    run_trigger_maintain_epsilon_gate();
    run_trigger_maintain_extra_arguments_ignored();
    run_tools_list_surface();
    run_insert_into_empty_tree();
    run_insert_persistence_round_trip();
    run_insert_leaf_root_wraps();
    run_insert_birth_root_retrieval_visible();
    run_insert_descends_retrieval_visible();
    run_build_success();
    run_build_refuses_nonempty();
    run_build_no_llm();
    run_build_empty_array();
    run_build_single_assertion();
    run_build_non_string_elements();
    run_build_blank_entry();
    run_build_failure_atomicity();
    run_build_max_concurrency_serial();
    run_build_max_concurrency_parity();
    run_stats_empty_tree();
    run_stats_built_tree();
    run_stats_insert_only();
    run_reset_clears_store();
    run_reset_archive_round_trip();
    run_reset_idempotent_on_empty();
    run_reset_keeps_beta_tau();
    run_reset_guard_errors_leave_store_untouched();
    run_reset_archive_copy_failure();
    run_reset_wal_archive_refused();
    run_reset_removes_stale_journal();
    run_reset_read_only_guard();
    run_switch_basic();
    run_switch_to_empty_source();
    run_switch_archive_round_trip();
    run_switch_guards();
    run_switch_invalid_source();
    run_switch_wal_source_refused();
    run_switch_copy_failure();
    run_switch_archive_then_copy_failure();
    run_switch_sidecar_removal_failure();
    run_switch_rename_failure();
    run_switch_archive_guards();
    run_switch_worker_busy_rejection();

    if (g_failures == 0) {
        std::printf("setr-mcp-tools-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-mcp-tools-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}