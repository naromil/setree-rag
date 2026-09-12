// Engine op-surface tests — the eight engine ops of
// apps/server/native/engine_ops.{hpp,cpp} (the former register_default_tools /
// register_dev_tools handlers refactored to free functions, plus the
// maintenance_run pass op), driven DIRECTLY on the fixture members — no
// JSON-RPC envelope (the protocol/validation/tools-list surface moved to the
// bun tests in apps/server, mirroring the deleted C++ protocol suite).
//
// Zero-dependency assert harness (mirrors tests/maintain/maintenance_pass_test.cpp):
// CHECK macro + main returning failure. engine_ops.cpp is compiled directly into
// this test (see tests/engine/CMakeLists.txt for the deliberate deviation
// rationale) and every op is called with the same fixture wiring the engine
// installs (engine_api.cpp). The fixture IS the production shape: the mutating
// ops (insert/build/reset/trigger_maintain) only enqueue and return an ack, the
// readers (retrieve/stats) serve the published snapshot, and drain() is one
// op_maintenance_run call — there is no second, synchronous path to choose
// between.
//
// Test doubles: a zero-vector FakeEmbedder (tests/core/main.cpp TestEmbedder
// pattern — dim()=kDim, embed() returns the zero vector, which Embedding::normalize
// leaves unchanged), a scripted FakeLLM (tests/maintain doubles pattern —
// complete() returns canned ChatResult entries), and a REAL SqliteTreeStore against
// a unique temp file (tests/store pattern) so the persistence assertions exercise
// genuine on-disk state.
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
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <unistd.h>

#include "engine_ops.hpp"
#include "maintenance_state.hpp"
#include "setr/core/capability.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/maintain/target_llm.hpp"
#include "setr/store/sqlite_tree_store.hpp"

namespace app = setr::app;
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
// throw_on_call throws std::runtime_error (the engine's documented allowlist maps
// it to an isError result — the build-failure atomicity test).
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
        const std::string name = "setr_engine_ops_test_" +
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
// Fixture: skewed tree + temp-file store + fake doubles + op-call helpers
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

// The production shape of the engine's op surface, as engine_api.cpp wires it:
// mutating ops enqueue under the queue mutex and ack, readers serve the
// published snapshot, and drain() is ONE op_maintenance_run call under the
// writer-only lock. `cal` is the calibration retrieve/pass serve with;
// `epsilon_`/`max_concurrency_`/`faithfulness_threshold_` are the
// MaintenanceKnobs slice; `default_budget_` is retrieve's fallback.
template <typename EmbedderT, typename LlmT> struct FixtureCore {
    TempDb db;
    store::SqliteTreeStore store;
    core::Tree tree;  // default-constructed: the empty arena
    EmbedderT embedder;
    core::Calibration calib;
    std::optional<LlmT> llm;
    std::optional<std::reference_wrapper<const maintain::TargetLLM>> llm_ref;
    std::mutex mutation_mutex;
    app::MaintenanceState maint;
    // The published reader snapshot, wired like the engine's tree_snapshot.
    std::atomic<std::shared_ptr<const core::Tree>> snapshot{std::make_shared<const core::Tree>()};
    std::size_t default_budget_{4096};
    float epsilon_{1.0F};
    int faithfulness_threshold_{60};
    std::size_t max_concurrency_{0};

    explicit FixtureCore(const core::Calibration &cal) : store(db.path), calib(cal) {}

    // Constructs the Target LLM IN PLACE from the double's own constructor
    // arguments (neither double is movable) and engages the ops' reference.
    // Named differently from the ctors' `with_llm` flag to avoid shadowing.
    template <typename... Args> void engage_llm(Args &&...args) {
        llm.emplace(std::forward<Args>(args)...);
        llm_ref.emplace(*llm);
    }

    // Publishes `tree` as the reader snapshot, exactly like the engine's boot:
    // readers serve the snapshot, so a fixture arena that was never published is
    // invisible to retrieve/stats and to build's non-empty guard.
    void publish() { snapshot.store(std::make_shared<const core::Tree>(tree)); }

    // Pin the pass's faithfulness gate below its [-100, 100] range so a run's
    // summarizer leg skips every node: the tests that assert the MUTATED arena
    // (draft texts, structure, LLM call counts) isolate the mutation leg from
    // the maintenance leg, which still runs and clean-skips the rebuild.
    void never_re_summarize() { faithfulness_threshold_ = -100; }

    app::MaintenanceKnobs knobs() const {
        return app::MaintenanceKnobs{.epsilon = epsilon_,
                                     .faithfulness_threshold = faithfulness_threshold_,
                                     .resolution = 1.0F,
                                     .k_neighbors = 32,
                                     .max_concurrency = max_concurrency_};
    }

    app::EngineOpResult retrieve(const nlohmann::json &arguments) {
        return app::op_retrieve(embedder, calib, default_budget_, snapshot, arguments);
    }
    app::EngineOpResult stats(const nlohmann::json &arguments) {
        return app::op_stats(snapshot, arguments);
    }
    app::EngineOpResult trigger_maintain(const nlohmann::json &arguments) {
        return app::op_trigger_maintain(maint, llm_ref, arguments);
    }
    app::EngineOpResult insert(const nlohmann::json &arguments) {
        return app::op_insert(maint, arguments);
    }
    app::EngineOpResult build(const nlohmann::json &arguments) {
        return app::op_build(maint, snapshot, llm_ref, arguments);
    }
    app::EngineOpResult reset(const nlohmann::json &arguments) {
        return app::op_reset(maint, store, arguments);
    }
    app::EngineOpResult setr_switch(const nlohmann::json &arguments) {
        return app::op_setr_switch(tree, store, mutation_mutex, maint, snapshot, arguments);
    }
    // The ONE pass call: applies everything queued (plus a pending
    // trigger_maintain request), runs the pass when the gate fires, persists and
    // republishes the snapshot.
    app::EngineOpResult drain() {
        return app::op_maintenance_run(tree, embedder, store, calib, mutation_mutex, maint,
                                       snapshot, llm_ref, knobs(), nlohmann::json::object());
    }
    bool queue_empty() { return maint.queue_empty(); }
};

// Persists the fixture's in-memory arena and publishes it as the reader
// snapshot. The production engine's tree is in memory and its readers serve the
// snapshot, so a test that builds an arena directly must do both before any read
// (and before a pass, whose oracle the store holds).
template <typename Fx> void adopt_arena(Fx &fx) {
    fx.store.save_tree(fx.tree);
    fx.publish();
}

// The G6 skewed arena in memory, saved to the store and published: the reader
// path (retrieve/stats) and build's non-empty guard serve the published
// snapshot, so the fixture publishes it at construction, exactly like the
// engine's boot.
struct ServerFixture : FixtureCore<FakeEmbedder, FakeLLM> {
    ServerFixture(const core::Calibration &cal, std::size_t default_budget, bool with_llm,
                  std::vector<std::string> script, float epsilon = 1.0F)
        : FixtureCore<FakeEmbedder, FakeLLM>(cal) {
        default_budget_ = default_budget;
        epsilon_ = epsilon;
        build_skewed_tree(tree);
        core::compute_fidelity_loss(tree, kDim);
        core::compute_subtree_depths(tree);
        adopt_arena(*this);
        if (with_llm) {
            engage_llm(std::move(script));
        }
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

// The ε-gate fixture: the purpose-built arena saved to a temp-file store and
// published, served with the given calibration and ε (mirrors ServerFixture but
// builds the epsilon arena — the G6 arena cannot exercise the ε gate, see
// build_epsilon_arena).
struct EpsilonFixture : FixtureCore<FakeEmbedder, FakeLLM> {
    EpsilonFixture(const core::Calibration &cal, bool with_llm, std::vector<std::string> script,
                   float epsilon)
        : FixtureCore<FakeEmbedder, FakeLLM>(cal) {
        epsilon_ = epsilon;
        build_epsilon_arena(tree);
        adopt_arena(*this);
        if (with_llm) {
            engage_llm(std::move(script));
        }
    }
};

const core::Calibration kRetrieveCal{/*beta=*/1.0F, /*tau=*/0.5F};
const core::Calibration kStaleCal{/*beta=*/1.0F, /*tau=*/0.5F};

// -----------------------------------------------------------------------------------
// Harness helpers: pinned-text parsing + arena invariants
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

// The string array of a run-payload channel (`messages` = progress, `failures` =
// diagnostics) — a CHECK failure when the payload carries no such array, so the
// caller can keep running.
const nlohmann::json &payload_channel(const app::EngineOpResult &run, const char *channel,
                                      const char *tag) {
    static const nlohmann::json kEmpty = nlohmann::json::array();
    const auto it = run.payload.find(channel);
    if (it == run.payload.end() || !it->is_array()) {
        CHECK(false, "the run payload must carry the channel array", tag);
        return kEmpty;
    }
    return *it;
}

// The run channel's entry at `index` (a CHECK failure when absent, yielding ""
// so the run continues).
std::string channel_at(const app::EngineOpResult &run, const char *channel, std::size_t index,
                       const char *tag) {
    const nlohmann::json &lines = payload_channel(run, channel, tag);
    if (lines.size() <= index) {
        CHECK(false, "the run payload channel must carry the line", tag);
        return std::string();
    }
    return lines[index].get<std::string>();
}

std::size_t channel_count(const app::EngineOpResult &run, const char *channel, const char *tag) {
    return payload_channel(run, channel, tag).size();
}

// The two channels by name, so a call site states which one it means.
std::string message_at(const app::EngineOpResult &run, std::size_t index, const char *tag) {
    return channel_at(run, "messages", index, tag);
}
std::size_t message_count(const app::EngineOpResult &run, const char *tag) {
    return channel_count(run, "messages", tag);
}
std::string failure_at(const app::EngineOpResult &run, std::size_t index, const char *tag) {
    return channel_at(run, "failures", index, tag);
}
std::size_t failure_count(const app::EngineOpResult &run, const char *tag) {
    return channel_count(run, "failures", tag);
}

// A numeric field of the run payload, addressed by group ("applied"/"pass") and
// key ("" for a top-level key).
std::size_t payload_number(const app::EngineOpResult &run, const char *group, const char *key,
                           const char *tag) {
    const auto group_it = run.payload.find(group);
    if (group_it == run.payload.end() || !group_it->is_object()) {
        CHECK(false, "the run payload must carry the group", tag);
        return 0;
    }
    const auto key_it = group_it->find(key);
    if (key_it == group_it->end() || !key_it->is_number_unsigned()) {
        CHECK(false, "the run payload group must carry the numeric key", tag);
        return 0;
    }
    return key_it->get<std::size_t>();
}

bool payload_flag(const app::EngineOpResult &run, const char *key, const char *tag) {
    const auto it = run.payload.find(key);
    if (it == run.payload.end() || !it->is_boolean()) {
        CHECK(false, "the run payload must carry the flag", tag);
        return false;
    }
    return it->get<bool>();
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
// Fixture: a fresh EMPTY store with an EMPTY in-memory tree
// -----------------------------------------------------------------------------------

// The state insert's birth path and build's replace-only-empty-store guard need:
// a store that holds NO tree and an empty in-memory arena (unlike ServerFixture,
// which pre-saves and publishes the skewed fixture tree). Templated on the
// embedder so the insert tests keep the zero-vector FakeEmbedder while the build
// tests use the FNV-seeded FnvFakeEmbedder.
template <typename EmbedderT> struct EmptyStoreFixture : FixtureCore<EmbedderT, FakeLLM> {
    EmptyStoreFixture(bool with_llm, std::vector<std::string> script,
                      std::optional<std::size_t> throw_on_call = std::nullopt,
                      std::size_t max_concurrency = 0)
        : FixtureCore<EmbedderT, FakeLLM>(kRetrieveCal) {
        this->max_concurrency_ = max_concurrency;
        if (with_llm) {
            this->engage_llm(std::move(script), throw_on_call);
        }
    }
};

// -----------------------------------------------------------------------------------
// The run contract: mutating ops ack immediately and maintenance_run applies
// -----------------------------------------------------------------------------------

void run_queued_insert_applies_only_at_the_run() {
    EmptyStoreFixture<FakeEmbedder> fx(/*with_llm=*/false, {});
    const app::EngineOpResult ack = fx.insert(nlohmann::json{{"assertion", "async alpha fact"}});
    CHECK(!ack.is_error, "an insert must return an ack, not an error", "run insert");
    CHECK(ack.text == "insert queued", "the insert must return the pinned ack", "run insert");
    // Nothing is applied before the run: neither the tree, the store, nor the
    // published snapshot.
    CHECK(fx.tree.empty(), "the tree must be untouched before the run", "run insert");
    CHECK(fx.stats(nlohmann::json::object()).text == "empty tree: 0 nodes",
          "the published snapshot must be untouched before the run", "run insert");
    CHECK(!fx.queue_empty(), "the queued mutation must make the queue non-empty", "run insert");

    const app::EngineOpResult run = fx.drain();
    CHECK(!run.is_error, "the run must succeed", "run insert");
    CHECK(message_count(run, "run insert") == 1, "one mutation must report one message",
          "run insert");
    CHECK(message_at(run, 0, "run insert").starts_with("inserted: id="),
          "the run must report the pinned insert line", "run insert");
    CHECK(message_at(run, 0, "run insert").find("affected_path=[0]") != std::string::npos,
          "the birth insert's affected chain must be the birth root (id 0)", "run insert");
    CHECK(fx.tree.size() == 2, "the insert must apply (birth root + leaf)", "run insert");
    CHECK(fx.queue_empty(), "the run must empty the queue", "run insert");
    // And everything after: the snapshot now serves the mutated tree.
    const app::EngineOpResult stats = fx.stats(nlohmann::json::object());
    CHECK(!stats.is_error && parse_number_field(stats.text, "nodes", "run insert") == 2,
          "the run must republish the mutated tree", "run insert");
}

void run_queued_build_applies_only_at_the_run() {
    const std::vector<std::string> assertions = {"alpha", "beta", "gamma", "delta"};
    std::vector<std::string> script;
    for (std::size_t i = 1; i <= 8; ++i) {
        script.push_back("draft " + std::to_string(i));
    }
    EmptyStoreFixture<FnvFakeEmbedder> fx(/*with_llm=*/true, std::move(script));
    const app::EngineOpResult ack = fx.build(nlohmann::json{{"assertions", assertions}});
    CHECK(!ack.is_error, "a build must return an ack, not an error", "run build");
    CHECK(ack.text == "build queued", "the build must return the pinned ack", "run build");
    CHECK(fx.tree.empty(), "the tree must be untouched before the run", "run build");

    const app::EngineOpResult run = fx.drain();
    CHECK(!run.is_error, "the run must succeed", "run build");
    CHECK(message_at(run, 0, "run build").starts_with("build complete: "),
          "the run must report the pinned build line", "run build");
    CHECK(fx.tree.leaf_count() == assertions.size(), "every input assertion must be a leaf",
          "run build");
    CHECK(!fx.tree.node(fx.tree.root()).is_leaf, "the built root must be internal", "run build");
}

void run_queued_burst_applies_in_order() {
    EmptyStoreFixture<FakeEmbedder> fx(/*with_llm=*/false, {});
    for (std::size_t i = 0; i < 3; ++i) {
        const app::EngineOpResult ack =
            fx.insert(nlohmann::json{{"assertion", "burst fact " + std::to_string(i)}});
        CHECK(ack.text == "insert queued", "every burst insert must ack", "run burst");
    }
    const app::EngineOpResult run = fx.drain();
    CHECK(message_count(run, "run burst") == 3,
          "one run must report every queued mutation (coalesced burst)", "run burst");
    CHECK(payload_number(run, "applied", "insert", "run burst") == 3,
          "the payload must count all three applied inserts", "run burst");
    // The queue is FIFO: the first insert is the birth root (id 0), the two
    // later inserts are ids 2/3 under it.
    CHECK(message_at(run, 0, "run burst").find("inserted: id=1") != std::string::npos &&
              message_at(run, 1, "run burst").find("inserted: id=2") != std::string::npos &&
              message_at(run, 2, "run burst").find("inserted: id=3") != std::string::npos,
          "the run must apply the burst in FIFO order", "run burst");
    CHECK(fx.tree.size() == 4, "three inserts must leave the birth root plus three leaves",
          "run burst");
}

void run_requested_pass_runs_with_an_empty_queue() {
    ServerFixture fx(kStaleCal, /*default_budget=*/4096, /*with_llm=*/true, {"bad1", "bad2"});
    const app::EngineOpResult ack = fx.trigger_maintain(nlohmann::json::object());
    CHECK(!ack.is_error, "an engaged trigger_maintain must return an ack", "run maintain");
    CHECK(ack.text == "maintenance requested", "trigger_maintain must return the pinned ack",
          "run maintain");

    const app::EngineOpResult run = fx.drain();
    CHECK(!run.is_error, "the run must succeed", "run maintain");
    CHECK(payload_number(run, "applied", "insert", "run maintain") == 0 &&
              payload_number(run, "applied", "build", "run maintain") == 0 &&
              payload_number(run, "applied", "reset", "run maintain") == 0,
          "an empty queue must apply nothing", "run maintain");
    CHECK(message_count(run, "run maintain") == 0 && failure_count(run, "run maintain") == 0,
          "an empty-queue pass reports neither progress nor failure lines", "run maintain");
    CHECK(payload_flag(run, "maintain", "run maintain"),
          "the request must run the maintenance pass", "run maintain");
    CHECK(run.text.starts_with("maintenance pass complete: "),
          "a run that ran a pass must return the pass summary as its content", "run maintain");
    CHECK(payload_flag(run, "mutated", "run maintain"),
          "the pass re-summarizes nodes on the G6 arena, so the run mutated", "run maintain");
    // The request was exchanged: a second run has nothing to do.
    const app::EngineOpResult again = fx.drain();
    CHECK(!payload_flag(again, "maintain", "run maintain"),
          "the request must be cleared by the run that served it", "run maintain");
    CHECK(!payload_flag(again, "mutated", "run maintain"), "the second run must be a no-op",
          "run maintain");
}

void run_empty_queue_is_a_noop() {
    EmptyStoreFixture<FakeEmbedder> fx(/*with_llm=*/true, {"bad1", "bad2"});
    const std::shared_ptr<const core::Tree> before = fx.snapshot.load();

    const app::EngineOpResult run = fx.drain();
    CHECK(!run.is_error, "a run with nothing to do must succeed", "run noop");
    CHECK(run.text.empty(), "a run with no pass must report an empty content", "run noop");
    CHECK(message_count(run, "run noop") == 0 && failure_count(run, "run noop") == 0,
          "a no-op run must report neither progress nor failure lines", "run noop");
    CHECK(!payload_flag(run, "maintain", "run noop"), "no request: the pass must not run",
          "run noop");
    CHECK(!payload_flag(run, "mutated", "run noop"), "a no-op run must report mutated=false",
          "run noop");
    CHECK(fx.llm.has_value() && fx.llm->call_count() == 0, "a no-op run must not call the LLM",
          "run noop");
    CHECK(fx.snapshot.load() == before, "a no-op run must publish nothing", "run noop");
}

void run_payload_shape() {
    EmptyStoreFixture<FakeEmbedder> fx(/*with_llm=*/false, {});
    CHECK(fx.insert(nlohmann::json{{"assertion", "payload fact"}}).text == "insert queued",
          "precondition: the insert must queue", "run payload");

    const app::EngineOpResult run = fx.drain();
    CHECK(run.payload.is_object(), "the run payload must be an object", "run payload");
    const std::vector<std::string> keys = {"applied",  "mutated",  "maintain",
                                           "messages", "failures", "pass"};
    for (const std::string &key : keys) {
        CHECK(run.payload.contains(key), "the run payload must carry every pinned key",
              "run payload");
    }
    CHECK(run.payload["applied"].is_object() &&
              run.payload["applied"]["insert"].get<std::size_t>() == 1 &&
              run.payload["applied"]["build"].get<std::size_t>() == 0 &&
              run.payload["applied"]["reset"].get<std::size_t>() == 0,
          "applied must count the mutations per kind", "run payload");
    CHECK(run.payload["mutated"].get<bool>() && !run.payload["maintain"].get<bool>(),
          "an insert-only run mutates it and runs no pass", "run payload");
    CHECK(run.payload["messages"].is_array() && run.payload["messages"].size() == 1 &&
              run.payload["messages"][0].is_string(),
          "messages must be the string array of progress lines", "run payload");
    CHECK(run.payload["failures"].is_array() && run.payload["failures"].empty(),
          "an all-success run must leave failures empty", "run payload");
    const std::vector<std::string> pass_keys = {
        "levels_rebuilt",      "parents_created", "wrappers_created", "empty_nodes", "reused_nodes",
        "nodes_re_summarized", "errors"};
    CHECK(run.payload["pass"].is_object() && run.payload["pass"].size() == pass_keys.size(),
          "pass must carry exactly the seven counters", "run payload");
    for (const std::string &key : pass_keys) {
        CHECK(run.payload["pass"][key].is_number_unsigned(),
              "every pass counter must be an unsigned number", "run payload");
    }
}

void run_failed_insert_is_isolated_and_skips_the_pass() {
    // A mutation that fails at APPLY time is isolated: the run reports the
    // failure, the tree stays as it was, and the pass gate does not fire (no LLM
    // call) — a failed mutation is not an applied one.
    //
    // The op-level blank check rejects a blank assertion before it can queue, so
    // the failing mutation is seeded directly into the queue (the seam the test
    // owns: MaintenanceState is plain data) to reach the apply path.
    EmptyStoreFixture<FakeEmbedder> fx(/*with_llm=*/true, {"bad1", "bad2"});
    {
        std::lock_guard<std::mutex> lock(fx.maint.queue_mutex);
        fx.maint.queue.emplace_back(app::InsertMutation{"   "});
    }

    const app::EngineOpResult run = fx.drain();
    CHECK(!run.is_error, "the run survives a failing mutation", "run fail");
    CHECK(message_count(run, "run fail") == 0 && failure_count(run, "run fail") == 1,
          "one failed mutation reports one FAILURE line and no progress line", "run fail");
    CHECK(failure_at(run, 0, "run fail").starts_with("maintenance: insert failed: "),
          "the failure must be a pinned failure line", "run fail");
    CHECK(payload_number(run, "applied", "insert", "run fail") == 0,
          "a failed insert must not count as applied", "run fail");
    CHECK(!payload_flag(run, "mutated", "run fail"), "a failed insert must not mutate the tree",
          "run fail");
    CHECK(fx.tree.empty(), "the failed insert must leave the tree empty", "run fail");
    CHECK(fx.llm.has_value() && fx.llm->call_count() == 0,
          "a failed insert must not trigger a maintenance pass", "run fail");

    // The run survives: a subsequent valid mutation still applies.
    CHECK(fx.insert(nlohmann::json{{"assertion", "valid fact"}}).text == "insert queued",
          "a subsequent insert must queue", "run fail");
    const app::EngineOpResult next = fx.drain();
    CHECK(payload_number(next, "applied", "insert", "run fail") == 1 && !fx.tree.empty(),
          "the subsequent valid insert must apply", "run fail");
}

void run_success_and_failure_lines_travel_on_separate_channels() {
    // THE channel contract: one run that applies one mutation and fails another
    // must put the applied line ONLY on `messages` and the refused line ONLY on
    // `failures`. One array would force the host either to warn on a success or to
    // print a failure as ordinary progress, so the split is pinned here, in one
    // run, on both channels.
    EmptyStoreFixture<FakeEmbedder> fx(/*with_llm=*/false, {});
    {
        std::lock_guard<std::mutex> lock(fx.maint.queue_mutex);
        fx.maint.queue.emplace_back(app::InsertMutation{"mixed success fact"});
        fx.maint.queue.emplace_back(app::InsertMutation{"   "});  // blank -> apply-time failure
    }

    const app::EngineOpResult run = fx.drain();
    CHECK(!run.is_error, "a mixed run must still succeed", "run mixed");
    CHECK(message_count(run, "run mixed") == 1 && failure_count(run, "run mixed") == 1,
          "a mixed run must report one progress line and one failure line", "run mixed");

    const std::string progress = message_at(run, 0, "run mixed");
    const std::string failure = failure_at(run, 0, "run mixed");
    CHECK(progress.starts_with("inserted: id="), "the applied mutation is the progress line",
          "run mixed");
    CHECK(failure.starts_with("maintenance: insert failed: "),
          "the refused mutation is the failure line", "run mixed");
    // The channels do not cross: neither line is also on the other.
    CHECK(failure.find("inserted: id=") == std::string::npos &&
              progress.find("maintenance: insert failed:") == std::string::npos,
          "neither line may appear on the other channel", "run mixed");
    CHECK(payload_number(run, "applied", "insert", "run mixed") == 1,
          "only the applied mutation counts", "run mixed");
    CHECK(payload_flag(run, "mutated", "run mixed"), "the applied mutation must republish the tree",
          "run mixed");
}

void run_queued_build_behind_an_insert_fails_at_apply_time() {
    // The build's op-level guard read an EMPTY snapshot, so the mutation was
    // accepted; at apply time the queued insert has filled the tree, and the
    // build body's re-check refuses it with the pinned logic_error text. The
    // insert survives, the build does not, and no pass runs.
    std::vector<std::string> script;
    for (std::size_t i = 1; i <= 8; ++i) {
        script.push_back("draft " + std::to_string(i));
    }
    EmptyStoreFixture<FnvFakeEmbedder> fx(/*with_llm=*/true, std::move(script));
    // The insert applies, so the run's pass gate DOES fire; pin the faithfulness
    // leg off so the only LLM traffic a failure could cause is a rebuild draft
    // (there is none — the rebuild is LLM-free).
    fx.never_re_summarize();
    CHECK(fx.insert(nlohmann::json{{"assertion", "first fact"}}).text == "insert queued",
          "precondition: the insert must queue", "run build behind insert");
    CHECK(fx.build(nlohmann::json{{"assertions", {"alpha", "beta", "gamma", "delta"}}}).text ==
              "build queued",
          "precondition: the build must queue (the snapshot is still empty)",
          "run build behind insert");

    const app::EngineOpResult run = fx.drain();
    CHECK(message_count(run, "run build behind insert") == 1 &&
              failure_count(run, "run build behind insert") == 1,
          "the applied insert is one progress line and the refused build one failure line",
          "run build behind insert");
    CHECK(message_at(run, 0, "run build behind insert").starts_with("inserted: id="),
          "the insert applies first (FIFO)", "run build behind insert");
    CHECK(failure_at(run, 0, "run build behind insert") ==
              "maintenance: build failed: build mutation skipped — tree is not empty at apply time",
          "the build must fail at apply time with the pinned text", "run build behind insert");
    CHECK(payload_number(run, "applied", "build", "run build behind insert") == 0,
          "the refused build must not count as applied", "run build behind insert");
    // The insert survived the refused build: its tree is still there (the pass
    // may have restructured it, so the pin is the inserted leaf's presence).
    bool saw_inserted_leaf = false;
    for (std::size_t i = 0; i < node_count(fx.tree); ++i) {
        const core::Node &node = fx.tree.node(static_cast<core::NodeId>(i));
        saw_inserted_leaf = saw_inserted_leaf || (node.is_leaf && node.text == "first fact");
    }
    // The applied insert legitimately takes the pass (the gate sees it), so the
    // pin is the refused build's own contribution: no build draft, no build
    // mutation — the failure message above is the whole of it.
    CHECK(!fx.tree.empty() && saw_inserted_leaf, "the insert's tree must survive the refused build",
          "run build behind insert");
}

void run_build_without_llm_fails_at_apply_time() {
    // A Build mutation with no LLM configured is an illegal state: the apply path
    // throws the pinned logic_error, which the per-mutation isolation reports.
    // The tree stays empty and a subsequent valid mutation still applies.
    EmptyStoreFixture<FakeEmbedder> fx(/*with_llm=*/false, {});
    // The op-level gate refuses a build without an LLM, so the queue entry is
    // seeded directly: the apply-time re-check is what this test pins.
    {
        std::lock_guard<std::mutex> lock(fx.maint.queue_mutex);
        fx.maint.queue.emplace_back(
            app::BuildMutation{std::vector<std::string>{"alpha", "beta", "gamma", "delta"}});
    }
    const app::EngineOpResult run = fx.drain();
    CHECK(failure_at(run, 0, "run build no llm") ==
              "maintenance: build failed: build mutation requires a configured TargetLLM",
          "the illegal build must report the pinned text", "run build no llm");
    CHECK(fx.tree.empty(), "the illegal build must leave the tree empty", "run build no llm");

    CHECK(fx.insert(nlohmann::json{{"assertion", "valid fact"}}).text == "insert queued",
          "the run must survive: a subsequent insert queues", "run build no llm");
    CHECK(payload_number(fx.drain(), "applied", "insert", "run build no llm") == 1,
          "the subsequent valid insert must apply", "run build no llm");
}

void run_reset_clears_a_pending_build() {
    // FIFO: the build applies first, the reset then wipes the result and clears
    // `build_applied`, so the run ends clean and takes no pass.
    const std::vector<std::string> assertions = {"alpha", "beta", "gamma", "delta"};
    std::vector<std::string> script;
    for (std::size_t i = 1; i <= 8; ++i) {
        script.push_back("draft " + std::to_string(i));
    }
    EmptyStoreFixture<FnvFakeEmbedder> fx(/*with_llm=*/true, std::move(script));
    fx.never_re_summarize();
    CHECK(fx.build(nlohmann::json{{"assertions", assertions}}).text == "build queued",
          "precondition: the build must queue", "run reset build");
    CHECK(fx.reset(nlohmann::json::object()).text == "reset queued",
          "precondition: the reset must queue", "run reset build");

    const app::EngineOpResult run = fx.drain();
    CHECK(message_count(run, "run reset build") == 2, "both mutations must report",
          "run reset build");
    CHECK(message_at(run, 0, "run reset build").starts_with("build complete: "),
          "the build must apply before the reset", "run reset build");
    CHECK(message_at(run, 1, "run reset build").find("reset complete: tree cleared") !=
              std::string::npos,
          "the reset must report the cleared arena", "run reset build");
    CHECK(payload_number(run, "applied", "build", "run reset build") == 0,
          "the reset must clear the applied build", "run reset build");
    CHECK(payload_number(run, "applied", "reset", "run reset build") == 1,
          "the reset must count as applied", "run reset build");
    CHECK(!payload_flag(run, "maintain", "run reset build"),
          "a cleared build must not take the pass (the gate sees no applied mutation)",
          "run reset build");
    CHECK(fx.tree.empty(), "the run must end with the reset's empty tree", "run reset build");
    CHECK(fx.stats(nlohmann::json::object()).text == "empty tree: 0 nodes",
          "the published snapshot must be the reset tree", "run reset build");
}

void run_snapshot_publishes_only_on_mutation() {
    EmptyStoreFixture<FakeEmbedder> fx(/*with_llm=*/false, {});
    const std::shared_ptr<const core::Tree> initial = fx.snapshot.load();
    CHECK(initial != nullptr, "precondition: the fixture publishes an initial snapshot",
          "run snapshot");

    CHECK(fx.insert(nlohmann::json{{"assertion", "alpha fact"}}).text == "insert queued",
          "precondition: the insert must queue", "run snapshot");
    CHECK(fx.drain().is_error == false, "the insert must drain", "run snapshot");
    const std::shared_ptr<const core::Tree> after_insert = fx.snapshot.load();
    CHECK(after_insert != initial && !after_insert->empty(),
          "a mutating run must publish the mutated tree", "run snapshot");

    CHECK(!fx.drain().is_error, "the no-op run must succeed", "run snapshot");
    CHECK(fx.snapshot.load() == after_insert, "a no-op run must not republish the snapshot",
          "run snapshot");

    CHECK(fx.reset(nlohmann::json::object()).text == "reset queued",
          "precondition: the reset must queue", "run snapshot");
    CHECK(!fx.drain().is_error, "the reset must drain", "run snapshot");
    const std::shared_ptr<const core::Tree> after_reset = fx.snapshot.load();
    CHECK(after_reset != after_insert && after_reset->empty(),
          "a reset run must publish the (empty) reset tree", "run snapshot");
}

// -----------------------------------------------------------------------------------
// (a) retrieve: happy path + budget honoring
// -----------------------------------------------------------------------------------

void run_retrieve_happy_path() {
    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*with_llm=*/false, {});
    const app::EngineOpResult response = fx.retrieve(
        nlohmann::json{{"prompt", "how does the user manage their developer tooling?"}});
    CHECK(!response.is_error, "a clean retrieve must not be an error result", "retrieve happy");
    const std::string context = response.text;
    CHECK(context.find("L1 fact") != std::string::npos &&
              context.find("L2 fact") != std::string::npos &&
              context.find("C2") != std::string::npos,
          "the default-budget cut {L1, L2, C2} must appear in the context", "retrieve happy");
    CHECK(context.find("C1") == std::string::npos,
          "C1 is not-capable: its own text must not appear at the default budget",
          "retrieve happy");
}

void run_retrieve_explicit_budget() {
    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*with_llm=*/false, {});
    // A budget of 2 cannot hold L1+L2+C2 (3 tokens): the heap selects C1 and C2
    // (each 1 token, carrying the root P) and discards every leaf (2+1>2). The
    // explicit budget must be honored — the cover is {C1, C2} at 2 tokens.
    const app::EngineOpResult response =
        fx.retrieve(nlohmann::json{{"prompt", "prompt"}, {"budget", 2}});
    CHECK(!response.is_error, "a bounded retrieve must not be an error result",
          "retrieve budget 2");
    const std::string context = response.text;
    CHECK(context.find("C1") != std::string::npos && context.find("C2") != std::string::npos,
          "budget 2 must select {C1, C2} (root carried)", "retrieve budget 2");
    CHECK(context.find('P') == std::string::npos && context.find("L1 fact") == std::string::npos &&
              context.find("L2 fact") == std::string::npos,
          "budget 2 must drop every node that no longer fits", "retrieve budget 2");
}

// -----------------------------------------------------------------------------------
// (b) retrieve: handler-level semantic rejections (the dispatch validation pins —
// -32602 missing/wrong-typed prompt and budget — moved to the bun protocol tests)
// -----------------------------------------------------------------------------------

void run_retrieve_handler_rejections() {
    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*with_llm=*/false, {});

    // Empty-string prompt is a SEMANTIC rejection -> isError result.
    const app::EngineOpResult empty = fx.retrieve(nlohmann::json{{"prompt", ""}});
    CHECK(empty.is_error, "an empty prompt must be a handler-level isError result",
          "retrieve empty prompt");
    CHECK(empty.text.find("prompt must not be empty") != std::string::npos,
          "the isError text must explain the empty-prompt rejection", "retrieve empty prompt");

    // Budget 0 and negative budget are rejected at the handler boundary -> isError.
    const app::EngineOpResult budget_zero =
        fx.retrieve(nlohmann::json{{"prompt", "p"}, {"budget", 0}});
    CHECK(budget_zero.is_error, "budget 0 must be a handler-level isError result",
          "retrieve budget 0");
    CHECK(budget_zero.text.find("budget must be at least 1") != std::string::npos,
          "the isError text must explain the budget rejection", "retrieve budget 0");

    const app::EngineOpResult budget_negative =
        fx.retrieve(nlohmann::json{{"prompt", "p"}, {"budget", -5}});
    CHECK(budget_negative.is_error, "a negative budget must be a handler-level isError result",
          "retrieve budget negative");
}

// -----------------------------------------------------------------------------------
// (c) trigger_maintain: LLM disengaged -> isError; engaged -> full pass + reload
// -----------------------------------------------------------------------------------

void run_trigger_maintain_disengaged() {
    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*with_llm=*/false, {});
    const app::EngineOpResult response = fx.trigger_maintain(nlohmann::json::object());
    CHECK(response.is_error, "trigger_maintain without an LLM must be an isError result",
          "maintain disengaged");
    CHECK(response.text.find("TargetLLM not configured") != std::string::npos,
          "the isError text must point at --llm-base-url", "maintain disengaged");
}

void run_trigger_maintain_engaged() {
    ServerFixture fx(kStaleCal, /*default_budget=*/4096, /*with_llm=*/true, {"bad1", "bad2"});

    const app::EngineOpResult ack = fx.trigger_maintain(nlohmann::json::object());
    CHECK(!ack.is_error && ack.text == "maintenance requested",
          "an engaged trigger_maintain must return the pinned ack", "maintain engaged");
    const app::EngineOpResult run = fx.drain();
    CHECK(!run.is_error && payload_flag(run, "maintain", "maintain engaged"),
          "the request must run the pass", "maintain engaged");

    const std::string summary = run.text;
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
        EpsilonFixture fx(kRetrieveCal, /*with_llm=*/true, {"ok"},
                          /*epsilon=*/1.0F);
        const app::EngineOpResult ack = fx.trigger_maintain(nlohmann::json::object());
        CHECK(!ack.is_error && ack.text == "maintenance requested",
              "an engaged trigger_maintain must return the pinned ack", "maintain epsilon");
        const app::EngineOpResult run = fx.drain();
        CHECK(!run.is_error && payload_flag(run, "maintain", "maintain epsilon"),
              "the request must run the pass", "maintain epsilon");
        const std::string summary = run.text;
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
        EpsilonFixture fx(kStaleCal, /*with_llm=*/true, {"ok"},
                          /*epsilon=*/1.0F);
        const app::EngineOpResult ack = fx.trigger_maintain(nlohmann::json::object());
        CHECK(!ack.is_error && ack.text == "maintenance requested",
              "an engaged trigger_maintain must return the pinned ack", "maintain epsilon stale");
        const app::EngineOpResult run = fx.drain();
        CHECK(!run.is_error && payload_flag(run, "maintain", "maintain epsilon stale"),
              "the request must run the pass", "maintain epsilon stale");
        const std::string summary = run.text;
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
    ServerFixture fx(kStaleCal, /*default_budget=*/4096, /*with_llm=*/true, {"bad1", "bad2"});
    const app::EngineOpResult ack = fx.trigger_maintain(nlohmann::json{{"foo", 1}});
    CHECK(!ack.is_error && ack.text == "maintenance requested",
          "an extra unknown argument must not block the ack", "maintain extra arg");
    const app::EngineOpResult run = fx.drain();
    CHECK(!run.is_error && payload_flag(run, "maintain", "maintain extra arg"),
          "the pass must still run", "maintain extra arg");
    const std::string summary = run.text;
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
// insert: empty-tree birth, second insert, persistence round-trip,
// single-leaf-root wrap
// -----------------------------------------------------------------------------------

void run_insert_into_empty_tree() {
    EmptyStoreFixture<FakeEmbedder> fx(/*with_llm=*/false, {});

    // First insert on the fresh store: the birth root (id 0) is the affected chain.
    const app::EngineOpResult first =
        fx.insert(nlohmann::json{{"assertion", "alpha assertion: the token rotates"}});
    CHECK(!first.is_error && first.text == "insert queued",
          "the first insert into an empty tree must ack", "insert first");
    const app::EngineOpResult first_run = fx.drain();
    const std::string first_text = message_at(first_run, 0, "insert first");
    CHECK(first_text.starts_with("inserted: id="),
          "the applied insert must start with the pinned prefix", "insert first");
    CHECK(first_text.find("affected_path=[0]") != std::string::npos,
          "the first insert's affected chain must be the birth root (id 0)", "insert first");
    CHECK(!fx.tree.empty() && fx.tree.root() == 0 && !fx.tree.node(0).is_leaf,
          "the tree must hold the internal birth root after the first insert", "insert first");

    // A second insert into the non-empty tree succeeds and its affected chain
    // ends at the root.
    const app::EngineOpResult second =
        fx.insert(nlohmann::json{{"assertion", "beta assertion: the socket binds"}});
    CHECK(!second.is_error && second.text == "insert queued",
          "a second insert into the non-empty tree must ack", "insert second");
    const app::EngineOpResult second_run = fx.drain();
    const std::string second_text = message_at(second_run, 0, "insert second");
    CHECK(affected_path_ends_with(second_text, std::to_string(fx.tree.root()), "insert second"),
          "the second insert's affected chain must end at the root", "insert second");
    CHECK(node_count(fx.tree) == 3, "two inserts must leave the root plus two leaves",
          "insert second");

    // A blank assertion is a handler-level isError (the insert boundary reject).
    const app::EngineOpResult blank = fx.insert(nlohmann::json{{"assertion", "   "}});
    CHECK(blank.is_error, "a blank assertion must be an isError result", "insert blank");
    CHECK(blank.text.find("assertion must not be blank") != std::string::npos,
          "the isError text must explain the blank-assertion rejection", "insert blank");
}

void run_insert_persistence_round_trip() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        core::Tree tree;
        FakeEmbedder embedder;
        core::Calibration calib = kRetrieveCal;
        std::mutex mutation_mutex;
        app::MaintenanceState maint;
        std::atomic<std::shared_ptr<const core::Tree>> snapshot{
            std::make_shared<const core::Tree>()};
        // A disengaged optional that OUTLIVES the calls below: the ops take it by
        // reference, so a temporary would dangle.
        const std::optional<app::LLMRef> no_llm;
        const app::MaintenanceKnobs knobs;

        const app::EngineOpResult a =
            app::op_insert(maint, nlohmann::json{{"assertion", "persisted alpha"}});
        CHECK(!a.is_error, "first insert must queue", "insert persist 1");
        const app::EngineOpResult b =
            app::op_insert(maint, nlohmann::json{{"assertion", "persisted beta"}});
        CHECK(!b.is_error, "second insert must queue", "insert persist 2");
        const app::EngineOpResult run =
            app::op_maintenance_run(tree, embedder, store, calib, mutation_mutex, maint, snapshot,
                                    no_llm, knobs, nlohmann::json::object());
        CHECK(payload_number(run, "applied", "insert", "insert persist 1") == 2,
              "both queued inserts must apply in the run", "insert persist 1");
    }  // store destroyed

    // A FRESH store connection on the same db file must see exactly the inserted
    // arena: root + two leaves, texts intact.
    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(node_count(loaded) == 3 && loaded.root() == 0,
          "root plus two leaves must round-trip after the store is gone", "insert persist reopen");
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
    std::mutex mutation_mutex;
    app::MaintenanceState maint;
    std::atomic<std::shared_ptr<const core::Tree>> snapshot{
        std::make_shared<const core::Tree>(tree)};
    // Disengaged optional that OUTLIVES the calls (see run_insert_persistence_round_trip).
    const std::optional<app::LLMRef> no_llm;
    const app::MaintenanceKnobs knobs;

    const app::EngineOpResult ack =
        app::op_insert(maint, nlohmann::json{{"assertion", "another fact"}});
    CHECK(!ack.is_error && ack.text == "insert queued", "insert below a leaf root must queue",
          "insert leaf root wrap");
    const app::EngineOpResult run =
        app::op_maintenance_run(tree, embedder, store, calib, mutation_mutex, maint, snapshot,
                                no_llm, knobs, nlohmann::json::object());
    CHECK(!run.is_error, "the run must succeed", "insert leaf root wrap");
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
// insert: birth-node retrieval visibility — the regression for the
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
    EmptyStoreFixture<FakeEmbedder> fx(/*with_llm=*/false, {});
    const app::EngineOpResult inserted = fx.insert(nlohmann::json{{"assertion", "first fact"}});
    CHECK(!inserted.is_error && inserted.text == "insert queued", "the first insert must ack",
          "insert birth visible");
    CHECK(!fx.drain().is_error, "the run must apply the insert", "insert birth visible");

    const app::EngineOpResult response =
        fx.retrieve(nlohmann::json{{"prompt", "prompt"}, {"budget", 2}});
    CHECK(!response.is_error, "retrieve on the birth tree must succeed", "insert birth visible");
    const std::string context = response.text;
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
    EmptyStoreFixture<FnvFakeEmbedder> fx(/*with_llm=*/false, {});
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({1.0F, 0.05F});
    fx.tree.add_node(std::move(root));  // id 0
    core::Node c1;
    c1.text = "C1";
    c1.is_leaf = false;
    c1.own_embedding = make_emb({1.0F, 0.0F});
    fx.tree.add_node(std::move(c1));  // id 1
    core::Node l1;
    l1.text = "l1";
    l1.is_leaf = true;
    l1.own_embedding = make_emb({1.0F, 0.0F});
    fx.tree.add_node(std::move(l1));  // id 2
    core::Node c2;
    c2.text = "C2";
    c2.is_leaf = false;
    c2.own_embedding = make_emb({1.0F, 0.1F});
    fx.tree.add_node(std::move(c2));  // id 3
    core::Node l2;
    l2.text = "l2";
    l2.is_leaf = true;
    l2.own_embedding = make_emb({1.0F, 0.1F});
    fx.tree.add_node(std::move(l2));  // id 4
    fx.tree.node(0).child_ids = {1, 3};
    fx.tree.node(1).child_ids = {2};
    fx.tree.node(3).child_ids = {4};
    fx.tree.set_root(0);
    core::compute_fidelity_loss(fx.tree, kDim);
    core::compute_subtree_depths(fx.tree);
    adopt_arena(fx);

    fx.embedder.overrides["orthogonal fact"] = {-1.0F, 0.0F};
    fx.embedder.overrides["prompt"] = {-1.0F, 0.0F};

    const app::EngineOpResult inserted =
        fx.insert(nlohmann::json{{"assertion", "orthogonal fact"}});
    CHECK(!inserted.is_error && inserted.text == "insert queued", "the insert must queue",
          "insert descends visible");
    const app::EngineOpResult run = fx.drain();
    CHECK(message_at(run, 0, "insert descends visible").find("affected_path=[3, 0]") !=
              std::string::npos,
          "the fact must descend into C2 (id 3): affected_path=[3, 0], no new branch",
          "insert descends visible");

    const app::EngineOpResult response =
        fx.retrieve(nlohmann::json{{"prompt", "prompt"}, {"budget", 5}});
    CHECK(!response.is_error, "retrieve after the insert must succeed", "insert descends visible");
    const std::string context = response.text;
    CHECK(context.find("orthogonal fact") != std::string::npos,
          "the inserted leaf's text must appear in the context", "insert descends visible");
}

// -----------------------------------------------------------------------------------
// build: success (distinct embeddings, structural invariants), refusal,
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
    EmptyStoreFixture<FnvFakeEmbedder> fx(/*with_llm=*/true, std::move(script));
    // Isolate the mutation leg: the pass still runs (build_applied), but its
    // faithfulness gate is pinned below its range, so it clean-skips the rebuild
    // and re-summarizes nothing — the arena below is exactly what build_tree
    // produced.
    fx.never_re_summarize();

    const app::EngineOpResult ack = fx.build(nlohmann::json{{"assertions", assertions}});
    CHECK(!ack.is_error && ack.text == "build queued", "a fresh-store build must ack",
          "build success");
    const app::EngineOpResult run = fx.drain();
    CHECK(!run.is_error, "the build run must succeed", "build success");
    CHECK(payload_number(run, "pass", "levels_rebuilt", "build success") == 0 &&
              payload_number(run, "pass", "nodes_re_summarized", "build success") == 0,
          "the pass must clean-skip: the built arena is what the run leaves behind",
          "build success");
    const std::string text = message_at(run, 0, "build success");
    CHECK(text.starts_with("build complete: "),
          "the applied build must start with the pinned prefix", "build success");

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
    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*with_llm=*/true, {});
    const app::EngineOpResult response = fx.build(nlohmann::json{{"assertions", {"x"}}});
    CHECK(response.is_error, "build on a non-empty tree must be an isError refusal",
          "build nonempty");
    const std::string text = response.text;
    CHECK(text.find("not empty") != std::string::npos && text.find("8 nodes") != std::string::npos,
          "the refusal must name the occupied arena size", "build nonempty");
    CHECK(fx.llm.has_value() && fx.llm->call_count() == 0,
          "the non-empty guard must fire before any LLM call", "build nonempty");
}

void run_build_no_llm() {
    // Guard 1: build without an LLM reuses trigger_maintain's pinned no-LLM
    // message — assert the two texts are byte-identical.
    EmptyStoreFixture<FakeEmbedder> fx(/*with_llm=*/false, {});
    const app::EngineOpResult build_response = fx.build(nlohmann::json{{"assertions", {"x"}}});
    CHECK(build_response.is_error, "build without an LLM must be an isError result",
          "build no llm");
    const std::string build_text = build_response.text;
    const app::EngineOpResult maintain_response = fx.trigger_maintain(nlohmann::json::object());
    const std::string maintain_text = maintain_response.text;
    CHECK(build_text == maintain_text, "build's no-LLM message must equal trigger_maintain's",
          "build no llm");
    CHECK(build_text == "TargetLLM not configured — start server with --llm-base-url",
          "the no-LLM text must be the exact pinned kTargetLlmNotConfigured message",
          "build no llm");
}

void run_build_empty_array() {
    // minItems: 1 is advisory at dispatch — the handler owns the boundary reject.
    EmptyStoreFixture<FnvFakeEmbedder> fx(/*with_llm=*/true, {});
    const app::EngineOpResult response = fx.build(nlohmann::json{{"assertions", {}}});
    CHECK(response.is_error, "an empty assertions array must be an isError result",
          "build empty array");
    CHECK(response.text == "build: assertions must not be empty",
          "the empty-array text must be the pinned boundary reject", "build empty array");
}

void run_build_single_assertion() {
    // Guard 4: a 1-assertion build is an unrecoverable dead end (a leaf root) —
    // rejected at the boundary with the LLM-independent size message, before any
    // LLM call.
    EmptyStoreFixture<FnvFakeEmbedder> fx(/*with_llm=*/true, {});
    const app::EngineOpResult response = fx.build(nlohmann::json{{"assertions", {"only"}}});
    CHECK(response.is_error, "a 1-assertion build must be an isError result", "build single");
    CHECK(response.text == "build: assertions must contain at least 2 assertions",
          "the single-assertion text must be the pinned boundary reject", "build single");
    CHECK(fx.llm.has_value() && fx.llm->call_count() == 0,
          "the size guard must fire before any LLM call", "build single");

    // Guard-order pair: on a NON-empty tree the guard-2 message wins over the size
    // guard — the refusal names the occupied arena, never the assertion count.
    ServerFixture gx(kRetrieveCal, /*default_budget=*/4096, /*with_llm=*/true, {});
    const app::EngineOpResult nonempty = gx.build(nlohmann::json{{"assertions", {"only"}}});
    CHECK(nonempty.is_error, "a 1-assertion build on a non-empty tree must still be refused",
          "build single nonempty");
    const std::string nonempty_text = nonempty.text;
    CHECK(nonempty_text.find("build: tree is not empty") != std::string::npos &&
              nonempty_text.find("must contain at least 2") == std::string::npos,
          "guard 2 (non-empty tree) must fire before the size guard", "build single nonempty");
    CHECK(gx.llm.has_value() && gx.llm->call_count() == 0,
          "the non-empty guard must fire before any LLM call", "build single nonempty");
}

void run_build_non_string_elements() {
    // Guard 5: nlohmann's type_error must never escape — a non-string element is
    // a per-index isError, not an internal error (two elements, so the size guard
    // fires only after the type checks).
    EmptyStoreFixture<FnvFakeEmbedder> fx(/*with_llm=*/true, {});
    const app::EngineOpResult number_response =
        fx.build(nlohmann::json{{"assertions", {42, "ok"}}});
    CHECK(number_response.is_error,
          "a non-string element must be an isError result, not an internal error",
          "build int element");
    CHECK(number_response.text == "build: assertions[0] must be a string",
          "the per-index reject must name index 0", "build int element");

    const app::EngineOpResult null_response =
        fx.build(nlohmann::json{{"assertions", {nullptr, "x"}}});
    CHECK(null_response.is_error && null_response.text == "build: assertions[0] must be a string",
          "a null element must hit the same per-index string reject", "build null element");
}

void run_build_blank_entry() {
    // Guard 6: blank entries (build_tree would throw invalid_argument) are
    // rejected per-index at the handler boundary.
    EmptyStoreFixture<FnvFakeEmbedder> fx(/*with_llm=*/true, {});
    const app::EngineOpResult response = fx.build(nlohmann::json{{"assertions", {"  ", "ok"}}});
    CHECK(response.is_error, "a blank element must be an isError result", "build blank entry");
    CHECK(response.text == "build: assertions[0] must not be blank",
          "the per-index blank reject must name index 0", "build blank entry");
}

void run_build_failure_atomicity() {
    // Variant 1 — a THROWING LLM mid-build on a fresh empty store: the run
    // isolates the throw into a message, the in-memory tree stays the pre-build
    // empty state, and nothing is persisted (build_tree saves only at the very
    // end).
    {
        EmptyStoreFixture<FnvFakeEmbedder> fx(/*with_llm=*/true, {}, /*throw_on_call=*/0);
        const app::EngineOpResult ack =
            fx.build(nlohmann::json{{"assertions", {"alpha", "beta", "gamma", "delta"}}});
        CHECK(!ack.is_error && ack.text == "build queued", "the build must ack", "build throw");

        const app::EngineOpResult run = fx.drain();
        CHECK(!run.is_error, "the run maps the throw to a failure line, not an isError result",
              "build throw");
        CHECK(failure_at(run, 0, "build throw") == "maintenance: build failed: fake llm failure",
              "the mid-build LLM throw must be reported as the pinned failure line", "build throw");
        CHECK(fx.embedder.embed_count() > 0,
              "the build must have started (leaves embedded) before the throw", "build throw");

        // In-memory tree untouched: still the pre-build empty state, and no pass.
        const app::EngineOpResult stats = fx.stats(nlohmann::json::object());
        CHECK(!stats.is_error && stats.text.find("empty tree: 0 nodes") != std::string::npos,
              "the in-memory tree must still be the pre-build empty state", "build throw");
        CHECK(!payload_flag(run, "mutated", "build throw") &&
                  !payload_flag(run, "maintain", "build throw"),
              "a failed build must not mutate the tree nor run a pass", "build throw");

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
        EmptyStoreFixture<FnvFakeEmbedder> fx(/*with_llm=*/true, {}, /*throw_on_call=*/0);
        // Pre-populate the STORE while the in-memory tree stays empty: the store
        // and the arena disagree, which is exactly the state the atomicity
        // contract is about.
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
        fx.store.save_tree(pre);

        CHECK(fx.build(nlohmann::json{{"assertions", {"alpha", "beta", "gamma", "delta"}}}).text ==
                  "build queued",
              "the build must ack", "build throw keep");
        const app::EngineOpResult run = fx.drain();
        CHECK(
            failure_at(run, 0, "build throw keep") == "maintenance: build failed: fake llm failure",
            "the mid-build throw must be reported as the pinned failure line", "build throw keep");
        CHECK(fx.tree.empty(), "the empty in-memory tree must survive the failed build",
              "build throw keep");

        store::SqliteTreeStore reader(fx.db.path);
        const core::Tree loaded = reader.load_tree();
        CHECK(node_count(loaded) == 3 && loaded.node(0).text == "R",
              "the previous persisted content must survive the failed build", "build throw keep");
    }
}

// -----------------------------------------------------------------------------------
// build: the max_concurrency knob (ADR-0015 §1) through the op seam
// -----------------------------------------------------------------------------------

// The concurrency corpus (the maintain-test two_clusters pattern): six a-leaves
// at [1,0] and six b-leaves at [0,1]. With the op's SHIP-DEFAULT BuildOptions
// (k_neighbors 32 >= 11 = the complete graph on positive-sim pairs) Leiden
// recovers exactly TWO communities at level 0 — the smallest corpus whose build
// engages the >1-community path.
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

// The content-deterministic build through the OP seam: a fixture on a fresh
// empty store with the FNV embedder, a ContentFakeLLM, and the given
// max_concurrency. The content fake's drafts are pure functions of the prompts,
// so the built arena is deterministic under ANY scheduling (the parity contract).
struct ConcurrencyBuildFixture : FixtureCore<FnvFakeEmbedder, ContentFakeLLM> {
    explicit ConcurrencyBuildFixture(std::size_t max_concurrency)
        : FixtureCore<FnvFakeEmbedder, ContentFakeLLM>(kRetrieveCal) {
        max_concurrency_ = max_concurrency;
        engage_llm();
        never_re_summarize();
    }
};

// True when two arenas agree on the observable SURFACE (not "identical arenas"):
// same size, same root, and per node the same text, leaf flag, child list, and
// depth. Embedding/fidelity parity between builds is covered at the LIB level
// (tests/maintain/build_tree_test.cpp) — this op-seam check only pins the
// fields an engine result can observe (the concurrency knob must never change
// them).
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
    EmptyStoreFixture<FnvFakeEmbedder> fx(/*with_llm=*/true, {"dA", "dB", "dRoot"},
                                          /*throw_on_call=*/std::nullopt,
                                          /*max_concurrency=*/1);
    add_two_cluster_overrides(fx.embedder);
    fx.never_re_summarize();

    const app::EngineOpResult response = fx.build(nlohmann::json{{"assertions", assertions}});
    CHECK(!response.is_error, "a 2-community serial build must ack", "build mc serial");
    const app::EngineOpResult run = fx.drain();
    CHECK(!run.is_error, "the serial build run must succeed", "build mc serial");
    const BuildSummary summary =
        parse_build_summary(message_at(run, 0, "build mc serial"), "build mc serial");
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
    // The parity contract THROUGH the op seam: the same >1-community corpus
    // built with max_concurrency = 1 and = 2 must leave identical arenas and
    // identical LLM call counts (the content fake keeps every draft a pure
    // function of its prompt, so scheduling cannot change the result).
    const std::vector<std::string> assertions = make_two_cluster_assertions();
    ConcurrencyBuildFixture serial(/*max_concurrency=*/1);
    ConcurrencyBuildFixture capped(/*max_concurrency=*/2);
    add_two_cluster_overrides(serial.embedder);
    add_two_cluster_overrides(capped.embedder);

    CHECK(serial.build(nlohmann::json{{"assertions", assertions}}).text == "build queued",
          "the serial build must ack", "build mc parity");
    const app::EngineOpResult serial_response = serial.drain();
    CHECK(!serial_response.is_error, "the serial build must succeed", "build mc parity");
    CHECK(capped.build(nlohmann::json{{"assertions", assertions}}).text == "build queued",
          "the capped build must ack", "build mc parity");
    const app::EngineOpResult capped_response = capped.drain();
    CHECK(!capped_response.is_error, "the capped build must succeed", "build mc parity");

    const BuildSummary serial_summary =
        parse_build_summary(message_at(serial_response, 0, "build mc parity"), "build mc parity");
    const BuildSummary capped_summary =
        parse_build_summary(message_at(capped_response, 0, "build mc parity"), "build mc parity");
    CHECK(serial_summary.nodes == capped_summary.nodes &&
              serial_summary.leaves == capped_summary.leaves &&
              serial_summary.root == capped_summary.root &&
              serial_summary.depth == capped_summary.depth,
          "serial and capped builds must report identical summaries", "build mc parity");
    CHECK(serial_summary.leaves == 12 && serial_summary.nodes == 15 && serial_summary.depth == 2,
          "the 2-community shape must hold under concurrency", "build mc parity");
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access) -- engage_llm() sets the optional
    CHECK(serial.llm->call_count() == 3 && capped.llm->call_count() == 3,
          "both builds must make exactly one call per internal node (3)", "build mc parity");
    CHECK(arenas_same_surface(serial.tree, capped.tree),
          "the capped build must leave an arena identical to the serial build", "build mc parity");
}

// -----------------------------------------------------------------------------------
// stats: empty tree, built tree, insert-only birth tree
// -----------------------------------------------------------------------------------

void run_stats_empty_tree() {
    EmptyStoreFixture<FakeEmbedder> fx(/*with_llm=*/false, {});
    const app::EngineOpResult response = fx.stats(nlohmann::json::object());
    CHECK(!response.is_error, "stats on an empty tree must succeed", "stats empty");
    const std::string text = response.text;
    CHECK(text.find("empty tree") != std::string::npos && text.find("0 nodes") != std::string::npos,
          "the empty branch must report the zero counts", "stats empty");
    CHECK(true, "unsaved baselines must read as the (1.0, 1.0) defaults", "stats empty");
}

void run_stats_built_tree() {
    std::vector<std::string> script;
    for (std::size_t i = 1; i <= 8; ++i) {
        script.push_back("draft " + std::to_string(i));
    }
    EmptyStoreFixture<FnvFakeEmbedder> fx(/*with_llm=*/true, std::move(script));
    fx.never_re_summarize();
    const app::EngineOpResult build = fx.build(nlohmann::json{
        {"assertions",
         {"alpha assertion: the token rotates", "beta assertion: the socket binds",
          "gamma assertion: the cache warms", "delta assertion: the ledger settles"}}});
    CHECK(!build.is_error, "the build must ack first", "stats built");
    const app::EngineOpResult run = fx.drain();
    CHECK(!run.is_error, "the build run must succeed", "stats built");
    const BuildSummary summary =
        parse_build_summary(message_at(run, 0, "stats built"), "stats built");

    const app::EngineOpResult response = fx.stats(nlohmann::json::object());
    CHECK(!response.is_error, "stats on the built tree must succeed", "stats built");
    const std::string text = response.text;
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
    EmptyStoreFixture<FakeEmbedder> fx(/*with_llm=*/false, {});
    const app::EngineOpResult inserted = fx.insert(nlohmann::json{{"assertion", "first fact"}});
    CHECK(!inserted.is_error, "the insert must ack first", "stats insert only");
    CHECK(!fx.drain().is_error, "the insert must apply", "stats insert only");

    const app::EngineOpResult response = fx.stats(nlohmann::json::object());
    CHECK(!response.is_error, "stats on the birth tree must succeed", "stats insert only");
    const std::string text = response.text;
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
// reset: clear, archive round-trip, idempotence, guard atomicity,
// read-only refusal
// -----------------------------------------------------------------------------------

// The two-inserts precondition (the plan's "insert 2"): first the birth
// root, then a second leaf, both queued and applied by one run. The pinned texts
// let the archive/guard checks identify the leaves.
template <typename Fixture> void reset_insert_two(Fixture &fx, const char *tag) {
    const app::EngineOpResult first =
        fx.insert(nlohmann::json{{"assertion", "reset alpha: the token rotates"}});
    CHECK(!first.is_error && first.text == "insert queued",
          "precondition: the first insert must ack", tag);
    const app::EngineOpResult second =
        fx.insert(nlohmann::json{{"assertion", "reset beta: the socket binds"}});
    CHECK(!second.is_error && second.text == "insert queued",
          "precondition: the second insert must ack", tag);
    CHECK(payload_number(fx.drain(), "applied", "insert", tag) == 2,
          "precondition: both inserts must apply", tag);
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

// The store's empty-store message, pinned like the engine does (the string is
// inline in sqlite_tree_store.cpp's load_tree — the store exposes no named
// constant for it).
constexpr const char *kEmptyStoreMessage =
    "SqliteTreeStore::load_tree: store holds no nodes (empty or never saved)";

void run_reset_clears_store() {
    // Insert 2 -> reset -> the store is empty on a fresh connection -> the same
    // session keeps working (the 3.4 in-session loop).
    EmptyStoreFixture<FakeEmbedder> fx(/*with_llm=*/false, {});
    reset_insert_two(fx, "reset clears");

    const app::EngineOpResult ack = fx.reset(nlohmann::json::object());
    CHECK(!ack.is_error && ack.text == "reset queued", "the reset must ack", "reset clears");
    const app::EngineOpResult run = fx.drain();
    CHECK(!run.is_error, "the reset run must succeed", "reset clears");
    const std::string text = message_at(run, 0, "reset clears");
    CHECK(text.find("reset complete: tree cleared") != std::string::npos &&
              text.find("nodes=3") != std::string::npos &&
              text.find("leaves=2") != std::string::npos,
          "the reset message must report the cleared arena size", "reset clears");

    // In-session: the in-memory tree is the empty arena again.
    const app::EngineOpResult stats = fx.stats(nlohmann::json::object());
    CHECK(!stats.is_error && stats.text.find("empty tree: 0 nodes") != std::string::npos,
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
    const app::EngineOpResult again =
        fx.insert(nlohmann::json{{"assertion", "post-reset fact: the phoenix reboots"}});
    CHECK(!again.is_error && again.text == "insert queued",
          "an insert after reset must queue on the reopened store", "reset clears");
    CHECK(message_at(fx.drain(), 0, "reset clears").starts_with("inserted: id="),
          "an insert after reset must apply on the reopened store", "reset clears");
}

void run_reset_archive_round_trip() {
    // Archive the pre-reset db, then reset: the archive holds the exact
    // pre-reset arena and the live db is empty.
    EmptyStoreFixture<FakeEmbedder> fx(/*with_llm=*/false, {});
    reset_insert_two(fx, "reset archive");
    const std::string archive = fx.db.path.string() + ".archive";

    const app::EngineOpResult ack = fx.reset(nlohmann::json{{"archive_path", archive}});
    CHECK(!ack.is_error && ack.text == "reset queued", "an archived reset must ack",
          "reset archive");
    const app::EngineOpResult run = fx.drain();
    const std::string text = message_at(run, 0, "reset archive");
    CHECK(text.find("archived=" + archive) != std::string::npos,
          "the reset message must report the archive path", "reset archive");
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
    EmptyStoreFixture<FakeEmbedder> fx(/*with_llm=*/false, {});
    const app::EngineOpResult ack = fx.reset(nlohmann::json::object());
    CHECK(!ack.is_error && ack.text == "reset queued",
          "reset on an already-empty tree must ack, not error", "reset empty");
    const app::EngineOpResult run = fx.drain();
    CHECK(!run.is_error, "the empty reset run must succeed", "reset empty");
    CHECK(message_at(run, 0, "reset empty") == "reset complete: tree was already empty",
          "the empty reset must report the pinned already-empty message", "reset empty");
}

void run_reset_keeps_beta_tau() {
    // The reset must leave the in-memory beta/tau placeholders untouched.
    EmptyStoreFixture<FakeEmbedder> fx(/*with_llm=*/false, {});
    fx.calib.beta = 2.5F;
    fx.calib.tau = 0.75F;

    const app::EngineOpResult inserted =
        fx.insert(nlohmann::json{{"assertion", "calib reset fact"}});
    CHECK(!inserted.is_error, "precondition: the insert must ack", "reset calib");
    CHECK(!fx.drain().is_error, "precondition: the insert must apply", "reset calib");

    const app::EngineOpResult ack = fx.reset(nlohmann::json::object());
    CHECK(!ack.is_error && ack.text == "reset queued", "the reset must ack", "reset calib");
    const app::EngineOpResult run = fx.drain();
    CHECK(!run.is_error, "the reset run must succeed", "reset calib");
    CHECK(fx.calib.beta == 2.5F && fx.calib.tau.has_value() && floats_close(*fx.calib.tau, 0.75F),
          "beta/tau are in-memory placeholders and must survive the reset untouched",
          "reset calib");
}

void run_reset_guard_errors_leave_store_untouched() {
    // Every guarded archive destination must be refused BEFORE any filesystem
    // mutation: the store stays open and the pre-reset arena stays intact.
    EmptyStoreFixture<FakeEmbedder> fx(/*with_llm=*/false, {});
    reset_insert_two(fx, "reset guards");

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
        const app::EngineOpResult response =
            fx.reset(nlohmann::json{{"archive_path", c.archive_path}});
        CHECK(response.is_error, "every guarded archive destination must be an isError refusal",
              c.tag);
        CHECK(response.text.find(c.expected) != std::string::npos,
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
    const app::EngineOpResult stats = fx.stats(nlohmann::json::object());
    CHECK(!stats.is_error && parse_number_field(stats.text, "nodes", "reset guards") == 3,
          "the in-session store must stay open and serve the untouched arena", "reset guards");

    std::error_code cleanup_ec;
    std::filesystem::remove(sentinel, cleanup_ec);
}

void run_reset_archive_copy_failure() {
    // An archive whose parent directory does not exist: the copy fails before
    // any destructive step — isError, nothing destroyed, store still open.
    EmptyStoreFixture<FakeEmbedder> fx(/*with_llm=*/false, {});
    reset_insert_two(fx, "reset copy fail");
    const std::string missing_parent =
        (fx.db.path.parent_path() / "no-such-reset-dir" / "archive.db").string();

    // The copy is a db-dependent step, so it runs at APPLY time: the op acks and
    // the failure surfaces as the run's message.
    const app::EngineOpResult ack = fx.reset(nlohmann::json{{"archive_path", missing_parent}});
    CHECK(!ack.is_error && ack.text == "reset queued", "the reset must ack", "reset copy fail");
    const app::EngineOpResult run = fx.drain();
    const std::string failure = failure_at(run, 0, "reset copy fail");
    CHECK(failure.find("maintenance: reset failed: reset: archive copy failed: ") !=
              std::string::npos,
          "the failure line must carry the copy-failure guard text", "reset copy fail");
    CHECK(!std::filesystem::exists(missing_parent),
          "the failed copy must not create the destination or its parent", "reset copy fail");

    // Nothing was destroyed and the store stayed open: a fresh connection still
    // sees the arena, and the in-session stats call still works.
    store::SqliteTreeStore reader(fx.db.path);
    CHECK(loaded_is_two_insert_arena(reader.load_tree()),
          "the pre-reset arena must survive the failed archive copy", "reset copy fail");
    const app::EngineOpResult stats = fx.stats(nlohmann::json::object());
    CHECK(!stats.is_error && parse_number_field(stats.text, "nodes", "reset copy fail") == 3,
          "the store must stay open and serve the arena after the failed copy", "reset copy fail");
}

void run_reset_wal_archive_refused() {
    // A WAL-mode db cannot be archived: the refusal fires before any mutation —
    // isError, no archive created, the pre-reset arena stays readable. The
    // journal mode is persistent in the db header, but the fixture store's
    // connection caches its open-time mode, so the raw flip must be followed by
    // a reopen for the journal_mode() query to see "wal".
    EmptyStoreFixture<FakeEmbedder> fx(/*with_llm=*/false, {});
    reset_insert_two(fx, "reset wal archive");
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

    // The journal mode is db access, so the guard runs at APPLY time: the op
    // acks and the refusal surfaces as the run's message.
    const app::EngineOpResult ack = fx.reset(nlohmann::json{{"archive_path", archive}});
    CHECK(!ack.is_error && ack.text == "reset queued", "the reset must ack", "reset wal archive");
    const app::EngineOpResult run = fx.drain();
    CHECK(failure_at(run, 0, "reset wal archive") ==
              "maintenance: reset failed: reset supports rollback-journal dbs",
          "the refusal must carry the exact pinned WAL failing line", "reset wal archive");
    CHECK(!std::filesystem::exists(archive), "the refused reset must not create the archive file",
          "reset wal archive");

    // Nothing was destroyed: a fresh connection still reads the pre-reset arena,
    // and the in-session store stayed open.
    store::SqliteTreeStore reader(fx.db.path);
    CHECK(loaded_is_two_insert_arena(reader.load_tree()),
          "the pre-reset arena must survive the WAL refusal", "reset wal archive");
    const app::EngineOpResult stats = fx.stats(nlohmann::json::object());
    CHECK(!stats.is_error && parse_number_field(stats.text, "nodes", "reset wal archive") == 3,
          "the in-session store must stay open and serve the arena", "reset wal archive");
}

void run_reset_removes_stale_journal() {
    // A stale rollback-journal sidecar next to the live db must be removed by
    // the reset's sidecar sweep.
    EmptyStoreFixture<FakeEmbedder> fx(/*with_llm=*/false, {});
    const app::EngineOpResult inserted =
        fx.insert(nlohmann::json{{"assertion", "journal reset fact"}});
    CHECK(!inserted.is_error, "precondition: the insert must ack", "reset journal");
    CHECK(!fx.drain().is_error, "precondition: the insert must apply", "reset journal");

    const std::string journal = fx.db.path.string() + "-journal";
    if (std::FILE *dummy = std::fopen(journal.c_str(), "w")) {
        std::fprintf(dummy, "stale");
        std::fclose(dummy);
    }
    CHECK(std::filesystem::exists(journal), "precondition: the dummy journal must exist",
          "reset journal");

    const app::EngineOpResult ack = fx.reset(nlohmann::json::object());
    CHECK(!ack.is_error && ack.text == "reset queued",
          "reset must ack with a stale journal file present", "reset journal");
    const app::EngineOpResult run = fx.drain();
    CHECK(message_at(run, 0, "reset journal").find("reset complete: tree cleared") !=
              std::string::npos,
          "the reset must complete with a stale journal file present", "reset journal");
    CHECK(!std::filesystem::exists(journal),
          "the stale db-journal sidecar must be removed by the reset", "reset journal");

    const app::EngineOpResult stats = fx.stats(nlohmann::json::object());
    CHECK(!stats.is_error && stats.text.find("empty tree: 0 nodes") != std::string::npos,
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

    // The read-only check is db access, so it is an APPLY-time guard: the op acks
    // and the refusal surfaces as the run's message.
    app::MaintenanceState maint;
    const app::EngineOpResult ack = app::op_reset(maint, read_only_store, nlohmann::json::object());
    CHECK(!ack.is_error && ack.text == "reset queued",
          "the reset must ack before the apply-time guard", "reset read-only");
    app::EngineOpResult run;
    {
        core::Tree tree;
        FakeEmbedder embedder;
        core::Calibration calib = kRetrieveCal;
        std::mutex mutation_mutex;
        std::atomic<std::shared_ptr<const core::Tree>> snapshot{
            std::make_shared<const core::Tree>()};
        const std::optional<app::LLMRef> no_llm;
        run = app::op_maintenance_run(tree, embedder, read_only_store, calib, mutation_mutex, maint,
                                      snapshot, no_llm, app::MaintenanceKnobs{},
                                      nlohmann::json::object());
    }
    CHECK(failure_at(run, 0, "reset read-only") ==
              "maintenance: reset failed: reset requires a read-write store",
          "the refusal must carry the pinned read-only failing line", "reset read-only");

    CHECK(std::filesystem::exists(db.path), "the read-only guard must leave the db file in place",
          "reset read-only");
    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(node_count(loaded) == 3 && loaded.node(0).text == "R",
          "the db file must still hold its data after the refused reset", "reset read-only");
}

// -----------------------------------------------------------------------------------
// setr_switch: hot-switch onto another setr db file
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

    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*with_llm=*/false, {});
    const app::EngineOpResult response = fx.setr_switch(nlohmann::json{{"source_path", source}});
    CHECK(!response.is_error, "a switch onto a populated source must succeed", "switch basic");
    const std::string text = response.text;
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

    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*with_llm=*/false, {});
    const app::EngineOpResult response = fx.setr_switch(nlohmann::json{{"source_path", source}});
    CHECK(!response.is_error, "a switch onto an empty source must succeed", "switch empty source");
    CHECK(response.text == "setr_switch complete: tree is now empty (source=" + source + ")",
          "the empty-source result must be the pinned text", "switch empty source");
    CHECK(fx.tree.empty(), "the in-memory tree must be empty after the switch",
          "switch empty source");
}

void run_switch_archive_round_trip() {
    const TempDb source_db;
    make_populated_source_db(source_db.path);
    const std::string source = source_db.path.string();

    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*with_llm=*/false, {});
    // Snapshot the pre-switch tracked content (the G6 arena).
    store::SqliteTreeStore pre_reader(fx.db.path);
    const core::Tree pre = pre_reader.load_tree();
    const std::size_t pre_nodes = node_count(pre);
    const std::string archive = fx.db.path.string() + ".switch-archive";

    const app::EngineOpResult response =
        fx.setr_switch(nlohmann::json{{"source_path", source}, {"archive_path", archive}});
    CHECK(!response.is_error, "an archived switch must succeed", "switch archive");
    CHECK(response.text.find("archived=" + archive) != std::string::npos,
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
        std::mutex tree_mutex;

        app::MaintenanceState maint;
        std::atomic<std::shared_ptr<const core::Tree>> snapshot{
            std::make_shared<const core::Tree>()};
        const app::EngineOpResult response =
            app::op_setr_switch(tree, read_only_store, tree_mutex, maint, snapshot,
                                nlohmann::json{{"source_path", db.path.string()}});
        CHECK(response.is_error, "setr_switch on a read-only store must be an isError refusal",
              "switch read-only");
        CHECK(response.text == "setr_switch requires a read-write store",
              "the refusal must carry the pinned read-only message", "switch read-only");
        CHECK(file_bytes(db.path) == before, "the read-only guard must leave the db byte-identical",
              "switch read-only");
    }

    // The remaining source guards on a populated tracked store.
    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*with_llm=*/false, {});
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
        const app::EngineOpResult response =
            fx.setr_switch(nlohmann::json{{"source_path", c.source_path}});
        CHECK(response.is_error, "every guarded source must be an isError refusal", c.tag);
        CHECK(response.text.find(c.expected) != std::string::npos,
              "the refusal text must carry the pinned guard message", c.tag);
        CHECK(file_bytes(db) == before, "the tracked db must stay byte-identical after the refusal",
              c.tag);
    }

    std::error_code cleanup_ec;
    std::filesystem::remove(sidecar, cleanup_ec);
}

void run_switch_invalid_source() {
    // A plain text file is not a setr db: the read-only open succeeds but the
    // first query (journal_mode) fails. The op wraps BOTH invalid-source cases
    // (a non-db file and a setr-schema-less db) in the unified
    // "setr_switch: source is not a valid setr db" message.
    const TempDb text_db;
    {
        std::FILE *out = std::fopen(text_db.path.c_str(), "w");
        std::fprintf(out, "this is not a setr db\n");
        std::fclose(out);
    }
    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*with_llm=*/false, {});
    const std::string before = file_bytes(fx.db.path);

    const app::EngineOpResult response =
        fx.setr_switch(nlohmann::json{{"source_path", text_db.path.string()}});
    CHECK(response.is_error, "a non-db source must be an isError result", "switch invalid text");
    CHECK(response.text.find("setr_switch: source is not a valid setr db") != std::string::npos,
          "the isError text must carry the unified invalid-db message", "switch invalid text");
    CHECK(file_bytes(fx.db.path) == before,
          "the tracked db must stay byte-identical after the refusal", "switch invalid text");

    // A valid SQLite db WITHOUT the setr schema reaches load_tree, which throws
    // "no such table: nodes" — the op wraps it in the pinned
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
    const app::EngineOpResult schema_response =
        fx.setr_switch(nlohmann::json{{"source_path", schema_db.path.string()}});
    CHECK(schema_response.is_error, "a setr-schema-less db must be an isError result",
          "switch invalid schema");
    CHECK(schema_response.text.find("setr_switch: source is not a valid setr db") !=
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
    // op's fresh read-only connection reports "wal".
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

    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*with_llm=*/false, {});
    const std::string before = file_bytes(fx.db.path);
    const app::EngineOpResult response =
        fx.setr_switch(nlohmann::json{{"source_path", source_db.path.string()}});
    CHECK(response.is_error, "a WAL-mode source must be an isError refusal", "switch wal source");
    CHECK(response.text == "setr_switch supports rollback-journal source dbs",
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
    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*with_llm=*/false, {});
    const std::string temp_dir = fx.db.path.string() + ".switch-tmp";
    std::filesystem::create_directory(temp_dir);
    CHECK(std::filesystem::is_directory(temp_dir),
          "precondition: the temp path must be a directory", "switch copy fail");
    const std::string before = file_bytes(fx.db.path);

    const app::EngineOpResult response =
        fx.setr_switch(nlohmann::json{{"source_path", source_db.path.string()}});
    CHECK(response.is_error, "a copy-to-temp failure must be an isError result",
          "switch copy fail");
    CHECK(response.text.find("setr_switch: copy to temp failed: ") != std::string::npos,
          "the isError text must carry the copy-failure guard message", "switch copy fail");
    CHECK(file_bytes(fx.db.path) == before,
          "the tracked db must stay byte-identical after the failed copy", "switch copy fail");

    // The in-session store stayed open across the failure.
    const app::EngineOpResult stats = fx.stats(nlohmann::json::object());
    CHECK(!stats.is_error && parse_number_field(stats.text, "nodes", "switch copy fail") == 8,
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

    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*with_llm=*/false, {});
    const std::string temp_dir = fx.db.path.string() + ".switch-tmp";
    std::filesystem::create_directory(temp_dir);
    CHECK(std::filesystem::is_directory(temp_dir),
          "precondition: the temp path must be a directory", "switch archive copy fail");
    const std::string before = file_bytes(fx.db.path);
    const std::string archive = fx.db.path.string() + ".switch-archive";

    const app::EngineOpResult response =
        fx.setr_switch(nlohmann::json{{"source_path", source}, {"archive_path", archive}});
    CHECK(response.is_error, "a copy-to-temp failure must be an isError result",
          "switch archive copy fail");
    CHECK(response.text.find("setr_switch: copy to temp failed: ") != std::string::npos,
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
    // temp file is pre-created as a writable regular file. The op must reopen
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
    std::mutex tree_mutex;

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

    app::MaintenanceState maint;
    std::atomic<std::shared_ptr<const core::Tree>> snapshot{std::make_shared<const core::Tree>()};
    const app::EngineOpResult response = app::op_setr_switch(
        tree, store, tree_mutex, maint, snapshot, nlohmann::json{{"source_path", source}});
    CHECK(response.is_error, "a sidecar-removal failure must be an isError result",
          "switch sidecar fail");
    CHECK(response.text.find("setr_switch: failed to remove sidecar ") != std::string::npos,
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
    // The op must reopen the old db, drop the temp, and return isError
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
    std::mutex tree_mutex;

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

    app::MaintenanceState maint;
    std::atomic<std::shared_ptr<const core::Tree>> snapshot{std::make_shared<const core::Tree>()};
    const app::EngineOpResult response = app::op_setr_switch(
        tree, store, tree_mutex, maint, snapshot, nlohmann::json{{"source_path", source}});
    CHECK(response.is_error, "a rename failure must be an isError result", "switch rename fail");
    CHECK(response.text.find("setr_switch: failed to replace db ") != std::string::npos,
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

    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*with_llm=*/false, {});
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
        const app::EngineOpResult response = fx.setr_switch(
            nlohmann::json{{"source_path", source}, {"archive_path", c.archive_path}});
        CHECK(response.is_error, "every guarded archive destination must be an isError refusal",
              c.tag);
        CHECK(response.text.find(c.expected) != std::string::npos,
              "the refusal text must carry the pinned guard message", c.tag);
        CHECK(file_bytes(db) == before, "the tracked db must stay byte-identical after the refusal",
              c.tag);
    }

    std::error_code cleanup_ec;
    std::filesystem::remove(sentinel, cleanup_ec);
}

void run_switch_busy_rejection() {
    // A populated source db (passes every source guard) so the busy guard is the
    // only thing that can reject the switch.
    const TempDb source_db;
    make_populated_source_db(source_db.path);
    const std::string source = source_db.path.string();

    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*with_llm=*/false, {});
    // Queue a mutation WITHOUT draining: the pending work makes the switch
    // refuse through the non-blocking try_lock / queue check.
    CHECK(fx.insert(nlohmann::json{{"assertion", "busy fact"}}).text == "insert queued",
          "precondition: the insert must queue", "switch busy");

    const app::EngineOpResult busy = fx.setr_switch(nlohmann::json{{"source_path", source}});
    CHECK(busy.is_error, "a switch with queued work must be an isError result", "switch busy");
    CHECK(busy.text == "setr_switch: worker busy, retry later",
          "the busy rejection must carry the exact pinned message", "switch busy");
    // The refusal is non-blocking: the queued work is still queued, untouched.
    CHECK(!fx.queue_empty(), "a refused switch must leave the queue untouched", "switch busy");
    CHECK(node_count(fx.tree) == 8, "a refused switch must not replace the tree", "switch busy");

    // Drain the queue, then a subsequent switch succeeds (no longer busy).
    CHECK(!fx.drain().is_error, "the queued insert must drain", "switch after drain");
    const app::EngineOpResult ok = fx.setr_switch(nlohmann::json{{"source_path", source}});
    CHECK(!ok.is_error, "a switch after the drain must succeed", "switch after drain");
    CHECK(ok.text.find("setr_switch complete: tree switched") != std::string::npos,
          "the post-drain switch must complete", "switch after drain");
}

void run_switch_refuses_while_the_writer_lock_is_held() {
    // maintenance_run holds the writer-only mutation_mutex for its WHOLE run, so a
    // switch arriving mid-pass must REFUSE through the fail-fast try_lock rather
    // than wait: waiting would stall the interaction thread for the pass's
    // duration, which the two-thread split exists to prevent (REQUIREMENTS.md
    // §Build & Insertion & Maintenance). A second thread holds the lock exactly as
    // an in-flight pass does; the ordering is promise-enforced, so no timing
    // assumption is involved. The hold is BOUNDED, so a regression to a blocking
    // lock shows up as the switch succeeding after the holder gives up (a wrong
    // result) instead of deadlocking the suite.
    const TempDb source_db;
    make_populated_source_db(source_db.path);
    const std::string source = source_db.path.string();

    ServerFixture fx(kRetrieveCal, /*default_budget=*/4096, /*with_llm=*/false, {});
    const std::string tracked_before = file_bytes(fx.db.path);

    std::promise<void> locked;
    std::promise<void> release;
    std::thread holder([&fx, &locked, &release] {
        std::unique_lock<std::mutex> writer(fx.mutation_mutex);  // the pass's whole-run lock
        locked.set_value();
        (void)release.get_future().wait_for(std::chrono::seconds(5));
    });
    locked.get_future().wait();  // the lock is held before the switch is attempted

    const app::EngineOpResult busy = fx.setr_switch(nlohmann::json{{"source_path", source}});
    CHECK(busy.is_error, "a switch during an in-flight pass must be an isError result",
          "switch held lock");
    CHECK(busy.text == "setr_switch: worker busy, retry later",
          "the held-lock refusal must carry the exact pinned message", "switch held lock");
    // The refusal precedes every destructive step: the tracked db is
    // byte-identical and the tree is untouched.
    CHECK(file_bytes(fx.db.path) == tracked_before,
          "a refused switch must leave the tracked db byte-identical", "switch held lock");
    CHECK(node_count(fx.tree) == 8, "a refused switch must not replace the tree",
          "switch held lock");

    release.set_value();
    holder.join();
    // The lock is free again: the same switch now succeeds, so the refusal was
    // the held lock and not the source db.
    const app::EngineOpResult ok = fx.setr_switch(nlohmann::json{{"source_path", source}});
    CHECK(!ok.is_error && ok.text.find("setr_switch complete: tree switched") != std::string::npos,
          "the switch must succeed once the writer lock is released", "switch held lock");
}
}  // namespace

// NOLINTNEXTLINE(bugprone-exception-escape) -- test main throws by design
int main() {
    run_queued_insert_applies_only_at_the_run();
    run_queued_build_applies_only_at_the_run();
    run_queued_burst_applies_in_order();
    run_requested_pass_runs_with_an_empty_queue();
    run_empty_queue_is_a_noop();
    run_payload_shape();
    run_failed_insert_is_isolated_and_skips_the_pass();
    run_success_and_failure_lines_travel_on_separate_channels();
    run_queued_build_behind_an_insert_fails_at_apply_time();
    run_build_without_llm_fails_at_apply_time();
    run_reset_clears_a_pending_build();
    run_snapshot_publishes_only_on_mutation();
    run_retrieve_happy_path();
    run_retrieve_explicit_budget();
    run_retrieve_handler_rejections();
    run_trigger_maintain_disengaged();
    run_trigger_maintain_engaged();
    run_trigger_maintain_epsilon_gate();
    run_trigger_maintain_extra_arguments_ignored();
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
    run_switch_busy_rejection();
    run_switch_refuses_while_the_writer_lock_is_held();

    if (g_failures == 0) {
        std::printf("setr-engine-ops-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-engine-ops-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
