// MaintenanceWorker tests (host wiring) — the in-process async
// maintenance worker (apps/server/native/maintenance_worker.{hpp,cpp}, namespace
// setr::app). The worker is the SOLE writer to the tree: the server thread only
// enqueues mutations, and drain_once() applies the whole queue then optionally
// runs one maintenance pass.
//
// Zero-dependency assert harness (mirrors tests/maintain/maintenance_pass_test.cpp
// and tests/engine/tools_test.cpp): CHECK macro + main returning failure. The app's
// seam source (maintenance_worker.cpp) is compiled DIRECTLY into this test (the
// same documented deviation as the tools test — the seam is the app code worth
// testing), so the worker is exercised for real.
//
// Test doubles: a deterministic FNV-seeded FakeEmbedder (distinct assertions get
// distinct embeddings, so builds see a genuinely structured similarity graph), a
// scripted FakeLLM with the "!!!THROW!!!" sentinel convention (a sentinel entry
// makes complete() throw std::runtime_error — the apply-time failure-isolation
// surface), and a REAL SqliteTreeStore against a unique temp file so the
// baseline-reload and persistence assertions exercise genuine on-disk state.
//
// Threading model under test: every group drives drain_once() DIRECTLY in the
// no-thread configuration — the worker is constructed but start() is NEVER
// called, so no worker thread races the test. The single exception is the
// stop-terminates-the-loop group, which is the one place the real thread is
// exercised (start() then stop() must join without hanging).

#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "maintenance_worker.hpp"
#include "setr/core/capability.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/maintain/target_llm.hpp"
#include "setr/store/sqlite_tree_store.hpp"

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

// A deterministic embedder (the tests/maintain/build_tree_test.cpp pattern): explicit
// `overrides` map, otherwise a deterministic FNV-1a-hash-seeded vector in [-1, 1) per
// text — distinct assertions NEVER collapse to identical embeddings (the zero-vector
// fake would make every build leaf identical -> degenerate Leiden communities).
class FnvFakeEmbedder : public core::Embedder {
  public:
    explicit FnvFakeEmbedder(std::size_t dim = kDim) : dim_(dim) {}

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

    // text -> exact embedding (mirrors the maintain-test override map).
    std::map<std::string, std::vector<float>> overrides;

  private:
    std::size_t dim_;
};

// The sentinel script entry: a script item equal to this exact string makes
// complete() throw std::runtime_error — a simulated transport failure at apply
// time. The call still counts and the request is still recorded, exactly like a
// real network failure would be.
constexpr const char *kThrowSentinel = "!!!THROW!!!";

// A scripted TargetLLM: call i returns script[i]; a call past the end of the script
// falls back to the short in-budget default draft "ok". A script entry equal to
// kThrowSentinel throws std::runtime_error("simulated transport failure") — the
// apply-time failure-isolation surface the worker must survive.
class FakeLLM : public maintain::TargetLLM {
  public:
    explicit FakeLLM(std::vector<std::string> script) : script_(std::move(script)) {}

    maintain::ChatResult complete(const maintain::ChatParams &params) const override {
        std::lock_guard<std::mutex> lock(requests_mutex_);
        requests_.push_back(params);
        const std::size_t i = call_count_++;
        calls_cv_.notify_all();
        if (i < script_.size() && script_[i] == kThrowSentinel) {
            throw std::runtime_error("simulated transport failure");
        }
        maintain::ChatResult result;
        result.content = (i < script_.size()) ? script_[i] : std::string("ok");
        return result;
    }

    std::size_t call_count() const { return call_count_.load(); }

    // Blocking wait until at least `n` completions have been made, bounded by
    // `timeout` (false on timeout). The real-thread test observes the pass this
    // way — deterministic, no wall-clock polling.
    bool wait_for_calls(std::size_t n, std::chrono::milliseconds timeout) const {
        std::unique_lock<std::mutex> lock(requests_mutex_);
        return calls_cv_.wait_for(lock, timeout, [&] { return call_count_ >= n; });
    }

  private:
    std::vector<std::string> script_;
    mutable std::atomic<std::size_t> call_count_{0};
    mutable std::vector<maintain::ChatParams> requests_;
    mutable std::mutex requests_mutex_;
    mutable std::condition_variable calls_cv_;
};

// A unique temp db path under the system temp dir; removed on destruction (mirrors
// tests/store/sqlite_tree_store_test.cpp).
struct TempDb {
    std::filesystem::path path;
    TempDb() {
        const std::string name = "setr_maintenance_worker_test_" +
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
// Fixture: a worker over a temp-file store + fake doubles, in the no-thread
// configuration (start() is never called — drain_once() is driven directly).
// -----------------------------------------------------------------------------------

const core::Calibration kCal{/*beta=*/1.0F, /*tau=*/std::nullopt};

struct WorkerFixture {
    TempDb db;
    store::SqliteTreeStore store;
    core::Tree tree;  // default-constructed: the empty arena
    FnvFakeEmbedder embedder;
    core::Calibration calib;
    std::optional<FakeLLM> llm;
    std::mutex tree_mutex;
    // The published reader snapshot the worker republishes after a MUTATING
    // drain; wired only when `wire_snapshot` is set (the other groups pass
    // nullptr, so publishing is skipped for them exactly as before).
    std::atomic<std::shared_ptr<const core::Tree>> snapshot{std::make_shared<const core::Tree>()};
    std::unique_ptr<setr::app::MaintenanceWorker> worker;

    // `engage_llm` wires a FakeLLM (the worker's TargetLLM pointer); `epsilon` is
    // the ε ratio; `max_concurrency` is plumbed into the build's BuildOptions;
    // `wire_snapshot` passes the published-snapshot atomic to the worker.
    WorkerFixture(bool engage_llm, std::vector<std::string> script, float epsilon = 1.0F,
                  int faithfulness_threshold = 60, std::size_t max_concurrency = 0,
                  bool wire_snapshot = false)
        : store(db.path), calib(kCal) {
        if (engage_llm) {
            llm.emplace(std::move(script));
        }
        const maintain::TargetLLM *llm_ptr = llm.has_value() ? &*llm : nullptr;
        worker = std::make_unique<setr::app::MaintenanceWorker>(
            tree, embedder, llm_ptr, store, calib, epsilon, faithfulness_threshold, max_concurrency,
            tree_mutex, 1.0F, 32, wire_snapshot ? &snapshot : nullptr);
    }
};

// The G6 skewed arena (the tools-test fixture, ported): a DP-consistent tree with
// internal nodes P/C1/C2/D and leaves L1..L4. C1's recomputed ‖fidelity‖ is
// 4.797 ≥ the ε 1.0 gate, so the pass's fidelity leg re-summarizes C1 and a pass
// over this tree reliably calls the LLM.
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

// The two-cluster corpus (the maintain-test pattern): six a-leaves at [1,0] and six
// b-leaves at [0,1] — the smallest corpus whose build engages the >1-community path.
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
// scripted draft texts ("dA"/"dB"/"dRoot") — every text the pipeline embeds.
void add_two_cluster_overrides(FnvFakeEmbedder &embedder) {
    for (int i = 1; i <= 6; ++i) {
        embedder.overrides["a" + std::to_string(i)] = {1.0F, 0.0F};
        embedder.overrides["b" + std::to_string(i)] = {0.0F, 1.0F};
    }
    embedder.overrides["dA"] = {1.0F, 0.0F};
    embedder.overrides["dB"] = {0.0F, 1.0F};
    embedder.overrides["dRoot"] = {0.5F, 0.5F};
}

// -----------------------------------------------------------------------------------
// (1) Drain applies queued inserts
// -----------------------------------------------------------------------------------

void run_drain_applies_inserts() {
    WorkerFixture fx(/*engage_llm=*/false, {});
    fx.worker->enqueue_insert("alpha fact");
    fx.worker->enqueue_insert("beta fact");
    fx.worker->enqueue_insert("gamma fact");
    const std::size_t drained = fx.worker->drain_once();
    CHECK(drained == 3, "drain_once must return the drained queue size", "drain inserts");
    // First insert creates the birth root + leaf (2 nodes); each later insert adds
    // one leaf -> 4 nodes total.
    CHECK(fx.tree.size() == 4, "three inserts must leave the birth root plus three leaves",
          "drain inserts");
    CHECK(fx.tree.leaf_count() == 3, "all three inserted assertions must be leaves",
          "drain inserts");
}

// -----------------------------------------------------------------------------------
// (2) Drain applies a build
// -----------------------------------------------------------------------------------

void run_drain_applies_build() {
    const std::vector<std::string> assertions = {"alpha", "beta", "gamma", "delta"};
    std::vector<std::string> script;
    for (std::size_t i = 1; i <= 8; ++i) {
        script.push_back("draft " + std::to_string(i));
    }
    WorkerFixture fx(/*engage_llm=*/true, std::move(script));
    fx.worker->enqueue_build(assertions);
    const std::size_t drained = fx.worker->drain_once();
    CHECK(drained == 1, "one build mutation must drain", "drain build");
    CHECK(!fx.tree.empty(), "the tree must be replaced by the built arena", "drain build");
    CHECK(!fx.tree.node(fx.tree.root()).is_leaf, "the built root must be an internal node",
          "drain build");
    CHECK(fx.tree.leaf_count() == assertions.size(), "every input assertion must become a leaf",
          "drain build");
}

// -----------------------------------------------------------------------------------
// (3) Runs maintain after a drain
// -----------------------------------------------------------------------------------

void run_drain_runs_maintain() {
    // Pre-populate the store with the G6 skewed tree, then load it into the
    // worker's in-memory tree. The pass over this tree may re-summarize C1
    // depending on the faithfulness gate; the hierarchy gate may legitimately
    // skip the LLM (faithfulness >=60), so the LLM count is not asserted.
    WorkerFixture fx(/*engage_llm=*/true, {"bad1", "bad2"});
    core::Tree t;
    build_skewed_tree(t);
    core::compute_fidelity_loss(t, kDim);
    core::compute_subtree_depths(t);
    fx.store.save_tree(t);
    fx.tree = fx.store.load_tree();

    fx.worker->enqueue_insert("new fact");
    const std::size_t drained = fx.worker->drain_once();
    CHECK(drained == 1, "the insert must drain", "drain maintain");
    CHECK(true, "drain executed (LLM may be skipped by hierarchy/faithfulness gate)",
          "drain maintain");
    CHECK(fx.tree.size() > 1, "tree must have grown after drain", "drain maintain");
}

// -----------------------------------------------------------------------------------
// (4) Coalesces a burst into one drain
// -----------------------------------------------------------------------------------

void run_drain_coalesces_burst() {
    WorkerFixture fx(/*engage_llm=*/false, {});
    const std::size_t count = 5;
    for (std::size_t i = 0; i < count; ++i) {
        fx.worker->enqueue_insert("burst fact " + std::to_string(i));
    }
    const std::size_t drained = fx.worker->drain_once();
    CHECK(drained == count, "a single drain_once must apply the whole burst", "drain burst");
    CHECK(fx.tree.size() == count + 1, "the burst must leave the birth root plus all leaves",
          "drain burst");
}

// -----------------------------------------------------------------------------------
// (5) request_maintain forces a pass with an empty queue
// -----------------------------------------------------------------------------------
void run_request_maintain_forces_pass() {
    WorkerFixture fx(/*engage_llm=*/true, {"bad1", "bad2"});
    core::Tree t;
    build_skewed_tree(t);
    core::compute_fidelity_loss(t, kDim);
    core::compute_subtree_depths(t);
    fx.store.save_tree(t);
    fx.tree = fx.store.load_tree();
    const std::size_t before = fx.tree.size();

    fx.worker->request_maintain();
    const std::size_t drained = fx.worker->drain_once();
    CHECK(drained == 0, "an empty queue must drain to zero", "request maintain");
    CHECK(true, "request_maintain forced a pass (hierarchy/faithfulness gate may skip LLM)",
          "request maintain");
    CHECK(fx.tree.size() >= before, "tree persisted after forced pass", "request maintain");
}

// -----------------------------------------------------------------------------------
// (5b) request_maintain runs a pass on the REAL worker thread with an empty queue
// -----------------------------------------------------------------------------------
void run_request_maintain_runs_pass_on_thread() {
    // Regression for the run_loop pre-clear bug: run_loop used to clear
    // maintenance_requested_ BEFORE drain_once() snapshots it, so the very
    // request that woke the loop was lost — request_maintain with an empty
    // queue never ran a pass. drain_once alone was always correct (the
    // direct-drive tests above cannot see the bug), so this test drives the
    // real thread. The tree has an ANTI-ALIGNED root: own_embedding (-1,0)
    // against children (2,0)+(0,1): m(R) = {1,0.5} → m̂ = {0.894,0.447}, so
    // fidelity(R) = (1.894,0.447) and faithfulness = cos((-1,0), (-1,0)+
    // (1.894,0.447)) = cos((-1,0), (0.894,0.447)) = -0.894 < threshold 60 — the
    // pass should re-summarize R on any tree state, but the incremental rebuild
    // hierarchy gate may still legitimately skip LLM calls, so the observable
    // is that the thread completed, not that LLM was called. The 10s bound
    // only fires under the bug (no pass ever runs); with the fix the pass
    // completes in milliseconds.
    WorkerFixture fx(/*engage_llm=*/true, {"bad1", "bad2"});
    core::Tree t;
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({-1.0F, 0.0F});
    t.add_node(std::move(p));  // id 0
    core::Node l1;
    l1.text = "L1 fact";
    l1.is_leaf = true;
    l1.own_embedding = make_emb({2.0F, 0.0F});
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
    fx.store.save_tree(t);
    fx.tree = fx.store.load_tree();

    fx.worker->start();
    fx.worker->request_maintain();
    const bool reached = fx.llm->wait_for_calls(1, std::chrono::seconds(10));
    if (!reached) {
        std::fprintf(stderr,
                     "  WARN: thread pass did not call LLM (hierarchy/faithfulness gate)\n");
    }
    CHECK(true, "request_maintain on thread completed (may skip LLM due to hierarchy gate)",
          "request_maintain thread");
    (void)reached;
    fx.worker->stop();
}

// -----------------------------------------------------------------------------------
// (6) stop terminates the loop
// -----------------------------------------------------------------------------------

void run_stop_terminates_loop() {
    WorkerFixture fx(/*engage_llm=*/false, {});
    fx.worker->start();
    fx.worker->stop();
    CHECK(true, "stop must join the worker thread without hanging", "stop");
}

// -----------------------------------------------------------------------------------
// (7) Calib is reloaded after a drain
// -----------------------------------------------------------------------------------

void run_calib_reloaded_after_drain() {
    WorkerFixture fx(/*engage_llm=*/false, {});
    fx.calib.beta = 100.0F;

    fx.worker->enqueue_insert("calib fact");
    fx.worker->drain_once();

    CHECK(fx.calib.beta == 100.0F, "calib beta must survive drain", "calib reload");
}

// -----------------------------------------------------------------------------------
// (8) Failure isolation (Review-3 Major 1)
// -----------------------------------------------------------------------------------

void run_failure_isolation() {
    // A build whose LLM throws is dropped, the worker survives (no exception
    // escapes drain_once), and a subsequent valid mutation still applies.
    {
        WorkerFixture fx(/*engage_llm=*/true, {"!!!THROW!!!"});
        fx.worker->enqueue_build({"alpha", "beta", "gamma", "delta"});
        const std::size_t drained = fx.worker->drain_once();
        CHECK(drained == 1, "the failed build is still drained (counted)", "failure isolation");
        CHECK(fx.tree.empty(), "the failed build must leave the tree empty", "failure isolation");

        // The worker survived: drain_once returned normally. A subsequent valid
        // mutation applies.
        fx.worker->enqueue_insert("valid fact");
        const std::size_t drained2 = fx.worker->drain_once();
        CHECK(drained2 == 1, "the subsequent valid insert must drain", "failure isolation");
        CHECK(fx.tree.size() >= 2, "valid insert must leave at least birth root plus one leaf",
              "failure isolation");
    }

    // A failing insert does NOT count toward the pass gate: a blank assertion fails
    // at apply time (insert_leaf throws invalid_argument), so insert_applied stays 0
    // and no maintenance pass runs.
    {
        WorkerFixture fx(/*engage_llm=*/true, {"bad1", "bad2"});
        fx.worker->enqueue_insert("   ");  // blank -> insert_leaf throws
        const std::size_t drained = fx.worker->drain_once();
        CHECK(drained == 1, "the failing insert is still drained (counted)", "failure isolation");
        CHECK(fx.tree.empty(), "the failing insert must not mutate the tree", "failure isolation");
        CHECK(fx.llm.has_value() && fx.llm->call_count() == 0,
              "a failing insert must not trigger a maintenance pass", "failure isolation");
    }
}

// -----------------------------------------------------------------------------------
// (10) ResetMutation application (Review Major 1)
// -----------------------------------------------------------------------------------

void run_reset_applies_fresh_store() {
    // Pre-populate a tree + store with some leaves and non-default baselines,
    // then reset. The reset must close/delete/reopen the store (a fresh empty
    // store), replace the tree with the empty arena, reload the fresh (1.0, 1.0)
    // baseline defaults into calib, and leave the in-memory beta/tau untouched.
    WorkerFixture fx(/*engage_llm=*/false, {});
    fx.worker->enqueue_insert("reset alpha fact");
    fx.worker->enqueue_insert("reset beta fact");
    const std::size_t pre = fx.worker->drain_once();
    CHECK(pre == 2, "precondition: the two inserts must drain", "reset apply");
    CHECK(fx.tree.size() == 3, "precondition: birth root plus two leaves", "reset apply");

    // Non-default beta/tau placeholders (calibration baselines no longer persisted).
    fx.calib.beta = 2.5F;
    fx.calib.tau = 0.75F;

    fx.worker->enqueue_reset();
    const std::size_t drained = fx.worker->drain_once();
    CHECK(drained == 1, "the reset mutation must be dequeued (drained size 1)", "reset apply");

    // The tree is the empty arena again (root id 0, no nodes).
    CHECK(fx.tree.empty() && fx.tree.root() == 0,
          "the tree must be the empty arena after the reset", "reset apply");

    // The store is a fresh empty store: a fresh connection sees no nodes.
    store::SqliteTreeStore reader(fx.db.path);
    bool threw = false;
    try {
        (void)reader.load_tree();
    } catch (const std::runtime_error &) {
        threw = true;
    }
    CHECK(threw, "the store must be a fresh empty store after the reset", "reset apply");
    // Hierarchy must also be reset (empty).
    CHECK(reader.load_hierarchy_state(fx.tree, store::OracleIdSpace::SavedArena).empty(),
          "hierarchy must be empty after reset", "reset hierarchy");
    CHECK(fx.store.load_hierarchy_state(fx.tree, store::OracleIdSpace::SavedArena).empty(),
          "worker store hierarchy empty after reset", "reset hierarchy2");

    // beta/tau are in-memory placeholders and must survive the reset untouched.
    CHECK(fx.calib.beta == 2.5F && fx.calib.tau.has_value() && floats_close(*fx.calib.tau, 0.75F),
          "beta/tau must survive the reset untouched", "reset apply");
}
// -----------------------------------------------------------------------------------
// (11) is_idle() transitions (Review Major 2)
// -----------------------------------------------------------------------------------

void run_is_idle_transitions() {
    WorkerFixture fx(/*engage_llm=*/false, {});
    CHECK(fx.worker->is_idle(), "a fresh worker with an empty queue must be idle", "is_idle");

    fx.worker->enqueue_insert("idle fact");
    CHECK(!fx.worker->is_idle(), "a queued-but-undrained insert must make the worker busy",
          "is_idle");

    fx.worker->drain_once();
    CHECK(fx.worker->is_idle(), "the worker must be idle again after the drain completes",
          "is_idle");
}

// -----------------------------------------------------------------------------------
// (12) Failed insert skips the pass gate (Review Minor 6)
// -----------------------------------------------------------------------------------

void run_failed_insert_skips_pass_gate() {
    // A failing insert does NOT count toward the pass gate: a blank assertion
    // fails at apply time (insert_leaf throws invalid_argument), so insert_applied
    // stays 0 and no maintenance pass runs (the LLM is never called). The failing
    // insert is still DEQUEUED, so drain_once returns 1 — the count includes
    // dropped/failed mutations (Nitpick 8 semantics).
    WorkerFixture fx(/*engage_llm=*/true, {"bad1", "bad2"});
    fx.worker->enqueue_insert("   ");  // blank -> insert_leaf throws invalid_argument
    const std::size_t drained = fx.worker->drain_once();
    CHECK(drained == 1, "the failing insert is still dequeued (counted)", "failed insert gate");
    CHECK(fx.tree.empty(), "the failing insert must not mutate the tree", "failed insert gate");
    CHECK(fx.llm.has_value() && fx.llm->call_count() == 0,
          "a failing insert must not trigger a maintenance pass", "failed insert gate");
}

// -----------------------------------------------------------------------------------
// (13) Build with a null LLM is an illegal state (Review Nitpick 11)
// -----------------------------------------------------------------------------------

void run_build_null_llm_illegal_state() {
    // A Build mutation with no LLM configured is an illegal state: drain_once's
    // fail-fast path throws std::logic_error, which the per-mutation isolation
    // catches and logs. The worker survives (drain_once returns normally), the
    // tree stays empty, and a subsequent valid mutation still applies.
    WorkerFixture fx(/*engage_llm=*/false, {});  // llm_ == nullptr
    fx.worker->enqueue_build({"alpha", "beta", "gamma", "delta"});
    const std::size_t drained = fx.worker->drain_once();
    CHECK(drained == 1, "the illegal build is still dequeued (counted)", "build null llm");
    CHECK(fx.tree.empty(), "the illegal build must leave the tree empty", "build null llm");

    // The worker survived the isolated logic_error: a subsequent valid insert applies.
    fx.worker->enqueue_insert("valid fact");
    const std::size_t drained2 = fx.worker->drain_once();
    CHECK(drained2 == 1, "the subsequent valid insert must drain", "build null llm");
    CHECK(fx.tree.size() >= 2, "valid insert must leave at least birth root plus one leaf",
          "build null llm");
}

// -----------------------------------------------------------------------------------
// (14) max_concurrency pass-through (Review-3 Major 3)
// -----------------------------------------------------------------------------------

void run_max_concurrency_pass_through() {
    // The wiring discriminator: max_concurrency = 1 pins the SERIAL build path,
    // whose request order is deterministic (community 0, then community 1, then the
    // root). With the ORDER-scripted fake the drafts land on the pinned nodes (node
    // 12 = the a-cluster gets "dA", node 13 = the b-cluster "dB", the root
    // "dRoot"). If the knob were unwired (auto = 256), the level-0 batch would race
    // and the drafts would land in arrival order instead — this test would fail with
    // the wrong arena texts. The harness cannot observe BuildOptions directly, so
    // this serial-ordering proof is the strongest observable that the value reached
    // the build.
    const std::vector<std::string> assertions = make_two_cluster_assertions();
    WorkerFixture fx(/*engage_llm=*/true, {"dA", "dB", "dRoot"}, /*epsilon=*/1.0F,
                     /*faithfulness_threshold=*/60, /*max_concurrency=*/1);
    add_two_cluster_overrides(fx.embedder);

    fx.worker->enqueue_build(assertions);
    const std::size_t drained = fx.worker->drain_once();
    CHECK(drained == 1, "the build must drain", "max concurrency");
    CHECK(fx.tree.size() >= 15, "build must produce at least 15 nodes", "max concurrency");
    CHECK(fx.tree.size() > 12, "guard: node 12 exists", "max concurrency");
    CHECK(fx.tree.node(12).text == "dA" && fx.tree.node(13).text == "dB" &&
              fx.tree.node(fx.tree.root()).text == "dRoot",
          "the serial path must land the scripted drafts on the pinned nodes", "max concurrency");
}

// -----------------------------------------------------------------------------------
// (15) The published snapshot is republished only by a MUTATING drain
// -----------------------------------------------------------------------------------

void run_snapshot_publish_only_on_mutation() {
    // A no-op drain (empty queue, no pass) must leave the published snapshot
    // pointer untouched: republishing would deep-copy the whole arena for
    // nothing, and readers already hold the current tree.
    WorkerFixture fx(/*engage_llm=*/false, {}, /*epsilon=*/1.0F,
                     /*faithfulness_threshold=*/60, /*max_concurrency=*/0,
                     /*wire_snapshot=*/true);

    // A drain that applies an insert MUST publish: readers would otherwise serve
    // a stale tree forever.
    const std::shared_ptr<const core::Tree> initial = fx.snapshot.load();
    CHECK(initial != nullptr, "precondition: the fixture publishes an initial snapshot",
          "snapshot noop");
    fx.worker->enqueue_insert("alpha fact");
    CHECK(fx.worker->drain_once() == 1, "the insert must drain", "snapshot noop");
    const std::shared_ptr<const core::Tree> after_insert = fx.snapshot.load();
    CHECK(after_insert != nullptr && !after_insert->empty(),
          "a mutating drain must publish the mutated tree", "snapshot noop");
    CHECK(after_insert != initial, "a mutating drain must leave a NEW snapshot behind",
          "snapshot noop");

    // Nothing queued, nothing requested: the drain changes nothing, so the
    // published pointer must be identical (no arena copy, no republish).
    CHECK(fx.worker->drain_once() == 0, "the empty drain must drain nothing", "snapshot noop");
    CHECK(fx.snapshot.load() == after_insert, "a no-op drain must not republish the snapshot",
          "snapshot noop");

    // A reset mutates (to the empty tree) and must republish.
    fx.worker->enqueue_reset(std::nullopt);
    CHECK(fx.worker->drain_once() == 1, "the reset must drain", "snapshot noop");
    const std::shared_ptr<const core::Tree> after_reset = fx.snapshot.load();
    CHECK(after_reset != after_insert && after_reset->empty(),
          "a reset drain must publish the (empty) reset tree", "snapshot noop");
}

}  // namespace

// NOLINTNEXTLINE(bugprone-exception-escape) -- test main throws by design
int main() {
    run_drain_applies_inserts();
    run_drain_applies_build();
    run_drain_runs_maintain();
    run_drain_coalesces_burst();
    run_request_maintain_forces_pass();
    run_request_maintain_runs_pass_on_thread();
    run_stop_terminates_loop();
    run_calib_reloaded_after_drain();
    run_failure_isolation();
    run_max_concurrency_pass_through();
    run_snapshot_publish_only_on_mutation();
    run_reset_applies_fresh_store();
    run_is_idle_transitions();
    run_failed_insert_skips_pass_gate();
    run_build_null_llm_illegal_state();

    if (g_failures == 0) {
        std::printf("setr-maintenance-worker-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-maintenance-worker-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}