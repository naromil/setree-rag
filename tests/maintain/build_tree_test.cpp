// build_tree tests (slice 4f) — the deterministic initial-build pipeline
// (ADR-0004 §2a-§2b, ADR-0006 §4/§7, ADR-0017 §7): exact-kNN + Leiden +
// natural sub-clustering, singleton carry-forward with leaf wrapping
// (ADR-0020), bottom-up offset-aware summarization, and the INSIDE persistence
// of the full arena.
//
// Zero-dependency assert harness (mirrors the other maintain tests): CHECK macro
// + main returning failure. A FakeEmbedder (map overrides + deterministic
// FNV-1a-hash-seeded fallback, plus an embed counter) supplies 2-dim coordinates
// so every mean/cosine is hand-computable; a scripted FakeLLM with the default
// in-budget draft "ok" stands in for the Target LLM. Persistence cases drive the
// REAL SqliteTreeStore against a temp file; a NoopTreeStore absorbs saves
// elsewhere. Every text that flows through embed() (leaf texts AND draft texts)
// carries an explicit override.

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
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
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/core/tree_store.hpp"
#include "setr/maintain/build_tree.hpp"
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

// Floating-point equality within an explicit tolerance (binary-exact dyadic
// coordinates used in the hand-computed expectations stay well inside this).
constexpr double kTol = 1e-4;

// -----------------------------------------------------------------------------------
// Test doubles
// -----------------------------------------------------------------------------------

// A dimension-stable embedder for the maintenance path: explicit `overrides` for
// the assertion texts whose coordinates a test controls, otherwise a
// deterministic FNV-1a-hash-seeded vector in [-1, 1) so nothing degenerates to
// all-zeros. `embed_count()` exposes how many texts the pipeline embedded — the
// 0-leaf build must embed nothing.
class FakeEmbedder : public core::Embedder {
  public:
    explicit FakeEmbedder(std::size_t dim) : dim_(dim) {}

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

    // text -> exact embedding. An override MAY return a wrong-size vector; that is the
    // embedder-contract corruption the fail-fast tests rely on. Not safe to mutate
    // concurrently: embed() reads this map without a lock.
    std::map<std::string, std::vector<float>> overrides;

  private:
    std::size_t dim_;
    mutable std::atomic<std::size_t> embed_count_{0};
};

// A scripted TargetLLM: call i returns script[i]; a call past the end of the
// script falls back to the short in-budget default draft "ok" (a test that
// overshoots the intended call count degrades gracefully instead of throwing).
// Every request is copied so the tests can assert prompt shape and call order.
class FakeLLM : public maintain::TargetLLM {
  public:
    explicit FakeLLM(std::vector<std::string> script) : script_(std::move(script)) {}

    maintain::ChatResult complete(const maintain::ChatParams &params) const override {
        std::lock_guard<std::mutex> lock(requests_mutex_);
        requests_.push_back(params);
        const std::size_t i = call_count_++;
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
    mutable std::atomic<std::size_t> call_count_{0};
    mutable std::vector<maintain::ChatParams> requests_;
    mutable std::mutex requests_mutex_;
};

// The text of the FIRST child from a summarizer user message (the "Child 1: "
// line). The (C1) template always emits it for an internal parent, so the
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

// A content-deterministic TargetLLM (Phase 3 parity fakes): the reply is a
// PURE function of the user prompt — the first child's text is echoed back —
// so identical prompts always produce identical drafts no matter when or on
// which thread they run. Thread-safe exactly like FakeLLM: atomic call count +
// mutex-guarded request log (the Phase 1 pattern), so parallel builds can
// share one instance.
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
    // Copies of every request, in ARRIVAL order (nondeterministic under a
    // parallel batch — never assert order on a concurrent build).
    std::vector<maintain::ChatParams> requests() const {
        std::lock_guard<std::mutex> lock(requests_mutex_);
        return requests_;
    }

  private:
    mutable std::atomic<std::size_t> call_count_{0};
    mutable std::vector<maintain::ChatParams> requests_;
    mutable std::mutex requests_mutex_;
};

// A content-deterministic TargetLLM that ALSO throws a distinctive
// std::runtime_error when the user prompt contains `marker` — the Phase 3
// failure-parity fake. Deterministic in BOTH serial and parallel runs: the
// marker lives in exactly one community's prompt (a unique leaf text), so the
// same community's job throws regardless of scheduling; the batch then
// rethrows the lowest failing job index — the same type and message the serial
// path's first failing community throws.
class MarkerThrowLLM : public maintain::TargetLLM {
  public:
    explicit MarkerThrowLLM(std::string marker) : marker_(std::move(marker)) {}

    maintain::ChatResult complete(const maintain::ChatParams &params) const override {
        std::lock_guard<std::mutex> lock(requests_mutex_);
        requests_.push_back(params);
        ++call_count_;
        if (params.messages[1].content.find(marker_) != std::string::npos) {
            throw std::runtime_error("marker-throw fake llm failure");
        }
        maintain::ChatResult result;
        result.content = first_child_text(params);
        return result;
    }

    std::size_t call_count() const { return call_count_.load(); }

  private:
    std::string marker_;
    mutable std::atomic<std::size_t> call_count_{0};
    mutable std::vector<maintain::ChatParams> requests_;
    mutable std::mutex requests_mutex_;
};

// A TreeStore that absorbs saves without persisting — the abstract-interface
// test double for every case where persistence is not the thing under test.
class NoopTreeStore : public core::TreeStore {
  public:
    void save_tree(const core::Tree &) override {}
    core::Tree load_tree() const override {
        throw std::runtime_error("NoopTreeStore: load_tree unsupported in this test");
    }
    void save_calibration_baselines(float) override {}
    float load_calibration_baselines() const override { return 1.0F; }
};

// A TreeStore that FAILS LOUDLY on save — the Phase 3 failure-atomicity spy: a
// FAILED build must never reach store.save_tree (it runs only after the level
// loop), so if it does, this logic_error escapes where the LLM error was
// expected and the parity CHECK fails with the spy's message.
class SaveFailTreeStore : public core::TreeStore {
  public:
    void save_tree(const core::Tree &) override {
        throw std::logic_error("SaveFailTreeStore: save_tree reached by a failed build");
    }
    core::Tree load_tree() const override {
        throw std::runtime_error("SaveFailTreeStore: load_tree unsupported in this test");
    }
    void save_calibration_baselines(float) override {}
    float load_calibration_baselines() const override { return 1.0F; }
};

// The number of "Child N: " summary lines in a summarizer user message — the
// arity of the parent being summarized. The anchor lines use lowercase "child",
// so counting the capital "Child " prefix counts exactly the child lines.
std::size_t count_child_lines(const std::string &user) {
    std::size_t count = 0;
    std::size_t pos = 0;
    while ((pos = user.find("Child ", pos)) != std::string::npos) {
        ++count;
        pos += 6;
    }
    return count;
}

// An order-tracking TargetLLM (Phase 3 bottom-up test): records, per call, the
// number of children in the prompt (the parent's arity), in CALL ORDER. Returns
// the in-budget default draft "ok". Thread-safe like the other fakes.
class OrderTrackingLLM : public maintain::TargetLLM {
  public:
    maintain::ChatResult complete(const maintain::ChatParams &params) const override {
        std::lock_guard<std::mutex> lock(mutex_);
        child_counts_.push_back(count_child_lines(params.messages[1].content));
        ++call_count_;
        maintain::ChatResult result;
        result.content = "ok";
        return result;
    }

    std::size_t call_count() const { return call_count_.load(); }
    // The arity of every summarized parent, in call order.
    std::vector<std::size_t> child_counts() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return child_counts_;
    }

  private:
    mutable std::atomic<std::size_t> call_count_{0};
    mutable std::vector<std::size_t> child_counts_;
    mutable std::mutex mutex_;
};

// A unique temp DB path under the system temp dir; removed on destruction
// (mirrors tests/store/sqlite_tree_store_test.cpp).
struct TempDb {
    std::filesystem::path path;
    TempDb() {
        const std::string name = "setr_build_tree_test_" +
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
// Harness helpers
// -----------------------------------------------------------------------------------

bool floats_approx(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) {
        auto is_all_zero = [](const std::vector<float> &v) {
            for (float x : v) {
                if (std::fabs(static_cast<double>(x)) > kTol) {
                    return false;
                }
            }
            return true;
        };
        if (a.empty() && is_all_zero(b)) {
            return true;
        }
        if (b.empty() && is_all_zero(a)) {
            return true;
        }
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])) > kTol) {
            return false;
        }
    }
    return true;
}

// Number of nodes in the flat arena (Tree::size(), the dense count 0..N-1).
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

// True when exactly `leaf_count` leaf nodes are reachable from the root (the
// built arena's only leaves are the input leaves, so this proves every input
// leaf is reachable and no other leaf exists).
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

// True when every internal node's children are homogeneous in type (all leaves
// or all internal) — the Layer Invariant (ADR-0018 §1).
bool layer_invariant_holds(const core::Tree &t) {
    const std::size_t n = node_count(t);
    for (std::size_t i = 0; i < n; ++i) {
        const core::Node &node = t.node(static_cast<core::NodeId>(i));
        if (node.is_leaf) {
            continue;
        }
        if (node.child_ids.empty()) {
            return false;
        }
        const bool first_is_leaf = t.node(node.child_ids.front()).is_leaf;
        for (const core::NodeId child : node.child_ids) {
            if (t.node(child).is_leaf != first_is_leaf) {
                return false;
            }
        }
    }
    return true;
}

// -----------------------------------------------------------------------------------
// Phase 3 parity harness: circle-corpus builders + BIT-EXACT arena comparison
// -----------------------------------------------------------------------------------

// The j-th cluster point on the unit circle (the 8-cluster corpus below).
std::pair<float, float> circle_point(std::size_t j) {
    const double ang = 2.0 * 3.14159265358979323846 * static_cast<double>(j) / 8.0;
    return {static_cast<float>(std::cos(ang)), static_cast<float>(std::sin(ang))};
}

// The Phase 3 parity corpus: 8 clusters x 5 leaves; every leaf of a cluster
// shares ONE circle point, so Leiden deterministically recovers 8 communities
// at level 0 (> 1 -> the parallel batch runs there), 4 at level 1, then a
// single root over them — a >= 2-level build with a > 1-community level.
std::vector<maintain::LeafInput> make_circle_corpus() {
    std::vector<maintain::LeafInput> leaves;
    leaves.reserve(40);
    for (std::size_t j = 0; j < 8; ++j) {
        for (std::size_t l = 0; l < 5; ++l) {
            leaves.push_back(maintain::LeafInput{"L" + std::to_string(j * 10 + l)});
        }
    }
    return leaves;
}

// One circle-corpus build at the given concurrency with FRESH fakes (so the
// LLM call count is per-build). The content fake replies with a leaf text, so
// every embedded text (leaves AND drafts) hits the override map.
struct ParallelBuild {
    maintain::BuildResult result{};
    std::size_t llm_calls{0};
};

ParallelBuild build_circle_tree(const std::vector<maintain::LeafInput> &leaves,
                                std::size_t max_concurrency) {
    FakeEmbedder emb(2);
    for (std::size_t j = 0; j < 8; ++j) {
        const auto [x, y] = circle_point(j);
        for (std::size_t l = 0; l < 5; ++l) {
            emb.overrides["L" + std::to_string(j * 10 + l)] = {x, y};
        }
    }
    ContentFakeLLM llm;
    maintain::BuildOptions opts;
    opts.resolution = 1.0F;
    opts.k_neighbors = 8;  // 4 intra-cluster + 2 per adjacent cluster
    opts.max_concurrency = max_concurrency;
    NoopTreeStore store;

    ParallelBuild out;
    out.result = maintain::build_tree(leaves, emb, llm, store, opts);
    out.llm_calls = llm.call_count();
    return out;
}

// True when two float vectors are BIT-identical (raw bit patterns via
// bit_cast): the parity contract demands byte-identical arena content, so any
// -0.0/0.0 difference or reordering must FAIL loudly, not pass approximately.
bool bit_exact_floats(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i])) {
            return false;
        }
    }
    return true;
}

// True when two built arenas are IDENTICAL node-for-node: same size, same root,
// and per node the same text, is_leaf, child_ids, subtree_depth, loss, and
// BIT-EXACT own_embedding and fidelity (the Phase 3 serial-vs-parallel parity
// contract — the parallel batch must leave a byte-identical arena).
bool arenas_identical(const core::Tree &a, const core::Tree &b) {
    const std::size_t n = node_count(a);
    if (n != node_count(b) || a.root() != b.root()) {
        return false;
    }
    for (std::size_t i = 0; i < n; ++i) {
        const core::Node &na = a.node(static_cast<core::NodeId>(i));
        const core::Node &nb = b.node(static_cast<core::NodeId>(i));
        if (na.text != nb.text || na.is_leaf != nb.is_leaf || na.child_ids != nb.child_ids ||
            na.subtree_depth != nb.subtree_depth ||
            std::bit_cast<std::uint32_t>(na.loss) != std::bit_cast<std::uint32_t>(nb.loss) ||
            !bit_exact_floats(na.own_embedding.values, nb.own_embedding.values) ||
            !bit_exact_floats(na.fidelity, nb.fidelity)) {
            return false;
        }
    }
    return true;
}

// Fail-fast assertions: a call that throws the expected exception type returns
// true; any OTHER exception type propagates (a wrong-type throw is a loud test
// failure).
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
// (1) zero_leaves: an empty build — no embedding, no LLM call, an empty arena
// persisted (load_tree reports it loudly).
// -----------------------------------------------------------------------------------
void run_zero_leaves() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        FakeEmbedder emb(2);
        FakeLLM llm({});

        const maintain::BuildResult res =
            maintain::build_tree({}, emb, llm, store, maintain::BuildOptions{});

        CHECK(res.tree.empty(), "zero leaves must return an empty tree", "zero");
        CHECK(res.root == 0, "the empty build's root id must be 0", "zero");
        CHECK(llm.call_count() == 0, "zero leaves must never call the LLM", "zero");
        CHECK(emb.embed_count() == 0, "zero leaves must never embed", "zero");
    }

    store::SqliteTreeStore reader(db.path);
    bool threw = false;
    try {
        (void)reader.load_tree();
    } catch (const std::runtime_error &) {
        threw = true;
    }
    CHECK(threw, "the empty build must persist an empty set (load_tree throws)", "zero");
}

// -----------------------------------------------------------------------------------
// (2) one_leaf: a single atomic assertion becomes the leaf root — no LLM call,
// zero fidelity/loss, depth 0, persisted as 1 node.
// -----------------------------------------------------------------------------------
void run_one_leaf() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        FakeEmbedder emb(2);
        emb.overrides["solo"] = {1.0F, 0.0F};
        FakeLLM llm({});

        const maintain::BuildResult res = maintain::build_tree(
            {maintain::LeafInput{"solo"}}, emb, llm, store, maintain::BuildOptions{});

        CHECK(res.root == 0, "the single leaf must be the root (id 0)", "one");
        CHECK(node_count(res.tree) == 1, "one leaf must produce exactly one node", "one");
        const core::Node &n = res.tree.node(res.root);
        CHECK(n.is_leaf, "the single node must be a leaf", "one");
        CHECK(n.text == "solo", "the leaf must carry the input text", "one");
        CHECK(floats_approx(n.fidelity, {0.0F, 0.0F}) && n.loss == 0.0F,
              "the single leaf must be zero fidelity/loss", "one");
        CHECK(n.subtree_depth == 0, "a leaf's subtree depth must be 0", "one");
        core::Tree mutable_tree = res.tree;
        CHECK(!throws_logic_error([&] { core::compute_fidelity_loss(mutable_tree, 2); }),
              "the canonical DP must not throw over the single-leaf arena", "one");
        CHECK(llm.call_count() == 0, "one leaf must never call the LLM", "one");
        CHECK(emb.embed_count() == 1, "one leaf must embed exactly once", "one");
    }

    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(node_count(loaded) == 1, "the single-leaf build must round-trip as 1 node", "one");
}

// -----------------------------------------------------------------------------------
// (3) three_leaves_single_root: three identical leaves merge into ONE internal
// root with exactly one draft.
// -----------------------------------------------------------------------------------
void run_three_leaves_single_root() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        FakeEmbedder emb(2);
        for (const char *t : {"L1", "L2", "L3"}) {
            emb.overrides[t] = {1.0F, 0.0F};
        }
        emb.overrides["root draft"] = {1.0F, 0.0F};
        FakeLLM llm({"root draft"});

        const maintain::BuildResult res = maintain::build_tree(
            {maintain::LeafInput{"L1"}, maintain::LeafInput{"L2"}, maintain::LeafInput{"L3"}}, emb,
            llm, store, maintain::BuildOptions{});

        CHECK(node_count(res.tree) == 4, "3 leaves + 1 root must be 4 nodes", "three");
        CHECK(!res.tree.node(res.root).is_leaf, "the root must be internal", "three");
        CHECK(res.tree.node(res.root).child_ids == std::vector<core::NodeId>({0, 1, 2}),
              "the root must hold exactly the three leaves in order", "three");
        CHECK(res.tree.node(res.root).text == "root draft",
              "the root's summary must be the single scripted draft", "three");
        CHECK(llm.call_count() == 1, "three identical leaves need exactly one draft", "three");
        core::Tree mutable_tree = res.tree;
        CHECK(!throws_logic_error([&] { core::compute_fidelity_loss(mutable_tree, 2); }),
              "the canonical DP must not throw over the 4-node arena", "three");
        CHECK(res.tree.node(res.root).subtree_depth == 1,
              "the root's subtree depth must be 1 (leaves below)", "three");
    }

    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(node_count(loaded) == 4, "the 4-node build must round-trip", "three");
}

// -----------------------------------------------------------------------------------
// (4) two_clusters_multi_level: two orthogonal clusters (a1..a6 at [1,0],
// b1..b6 at [0,1]) produce two level-1 parents plus a root over them.
// -----------------------------------------------------------------------------------
void run_two_clusters_multi_level() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        FakeEmbedder emb(2);
        std::vector<maintain::LeafInput> leaves;
        for (int i = 1; i <= 6; ++i) {
            const std::string t = "a" + std::to_string(i);
            emb.overrides[t] = {1.0F, 0.0F};
            leaves.push_back(maintain::LeafInput{t});
        }
        for (int i = 1; i <= 6; ++i) {
            const std::string t = "b" + std::to_string(i);
            emb.overrides[t] = {0.0F, 1.0F};
            leaves.push_back(maintain::LeafInput{t});
        }
        emb.overrides["dA"] = {1.0F, 0.0F};
        emb.overrides["dB"] = {0.0F, 1.0F};
        emb.overrides["dRoot"] = {0.5F, 0.5F};
        FakeLLM llm({"dA", "dB", "dRoot"});

        maintain::BuildOptions opts;
        opts.resolution = 1.0F;
        opts.k_neighbors = 32;  // >= 11 -> complete graph on positive-sim pairs
        // The FakeLLM script is ORDER-scripted (dA before dB): pin the serial
        // path so the drafts land on the pinned nodes (Phase 3).
        opts.max_concurrency = 1;

        const maintain::BuildResult res = maintain::build_tree(leaves, emb, llm, store, opts);

        const core::NodeId root = res.root;
        CHECK(node_count(res.tree) == 15, "12 leaves + 2 level-1 + 1 root must be 15 nodes",
              "clusters");
        CHECK(llm.call_count() == 3 && llm.remaining() == 0,
              "the two cluster drafts + the root draft must be consumed exactly", "clusters");
        CHECK(res.tree.node(root).child_ids == std::vector<core::NodeId>({12, 13}),
              "the root must hold the two level-1 nodes in creation order", "clusters");
        CHECK(res.tree.node(12).child_ids == std::vector<core::NodeId>({0, 1, 2, 3, 4, 5}),
              "the first level-1 node must hold the [1,0] cluster", "clusters");
        CHECK(res.tree.node(13).child_ids == std::vector<core::NodeId>({6, 7, 8, 9, 10, 11}),
              "the second level-1 node must hold the [0,1] cluster", "clusters");
        CHECK(res.tree.node(12).text == "dA" && res.tree.node(13).text == "dB" &&
                  res.tree.node(root).text == "dRoot",
              "each internal node must carry its own draft text", "clusters");

        CHECK(all_leaves_reachable(res.tree, 12), "all 12 leaves must be reachable from the root",
              "clusters");
        core::Tree mutable_tree = res.tree;
        CHECK(!throws_logic_error([&] { core::compute_fidelity_loss(mutable_tree, 2); }),
              "the canonical DP must not throw over the built arena", "clusters");
        CHECK(res.tree.node(root).subtree_depth == 2,
              "the root's subtree depth must be 2 (root -> level-1 -> leaves)", "clusters");
    }

    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(node_count(loaded) == 15, "the 15-node build must round-trip", "clusters");
}

// -----------------------------------------------------------------------------------
// (5) flat_category: 20 identical leaves — Leiden cannot separate them, so the
// build stays FLAT: one root holding all 20 leaves (no forced bisection). A wide
// node is not a budget hazard under the heap retrieval model (ADR-0017 §7).
// -----------------------------------------------------------------------------------
void run_flat_category() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        FakeEmbedder emb(2);
        std::vector<maintain::LeafInput> leaves;
        for (int i = 0; i < 20; ++i) {
            const std::string t = "L" + std::to_string(i);
            emb.overrides[t] = {1.0F, 0.0F};
            leaves.push_back(maintain::LeafInput{t});
        }
        emb.overrides["ok"] = {1.0F, 0.0F};  // the root's in-budget draft
        FakeLLM llm({"ok"});

        maintain::BuildOptions opts;
        opts.resolution = 1.0F;
        opts.k_neighbors = 32;

        const maintain::BuildResult res = maintain::build_tree(leaves, emb, llm, store, opts);

        CHECK(node_count(res.tree) == 21, "20 leaves + 1 flat root = 21 nodes", "flat");
        CHECK(!res.tree.node(res.root).is_leaf, "the root must be internal", "flat");
        std::vector<core::NodeId> expected;
        for (std::size_t i = 0; i < 20; ++i) {
            expected.push_back(static_cast<core::NodeId>(i));
        }
        CHECK(res.tree.node(res.root).child_ids == expected,
              "the flat root must hold all 20 leaves in arena order", "flat");
        CHECK(res.tree.node(res.root).child_ids.size() == 20,
              "the flat root must hold 20 children (no arity cap)", "flat");
        CHECK(llm.call_count() == 1, "one flat root needs exactly one draft", "flat");
        CHECK(all_leaves_reachable(res.tree, 20), "all 20 leaves must be reachable from the root",
              "flat");
        CHECK(leaves_covered_exactly_once(res.tree, 20),
              "each input leaf must be covered exactly once", "flat");
        CHECK(no_orphan(res.tree), "no node may be orphaned", "flat");
        core::Tree mutable_tree = res.tree;
        CHECK(!throws_logic_error([&] { core::compute_fidelity_loss(mutable_tree, 2); }),
              "the canonical DP must not throw over the built arena", "flat");
    }

    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(node_count(loaded) == 21, "the flat build must round-trip as 21 nodes", "flat");
}

// -----------------------------------------------------------------------------------
// (6) guards: every contract violation throws before any embedding, LLM call, or
// mutation.
// -----------------------------------------------------------------------------------
void run_guards() {
    // Blank leaf text -> std::invalid_argument.
    {
        FakeEmbedder emb(2);
        FakeLLM llm({});
        NoopTreeStore store;
        const bool threw = throws_invalid_argument([&] {
            (void)maintain::build_tree({maintain::LeafInput{"   \t\n"}}, emb, llm, store,
                                       maintain::BuildOptions{});
        });
        CHECK(threw, "a blank leaf text must throw std::invalid_argument", "guard");
        CHECK(llm.call_count() == 0, "the blank-text guard must fire before any call", "guard");
    }

    // embedder.dim() == 0 -> std::logic_error.
    {
        FakeEmbedder emb(0);
        FakeLLM llm({});
        NoopTreeStore store;
        const bool threw = throws_logic_error([&] {
            (void)maintain::build_tree({maintain::LeafInput{"fact"}}, emb, llm, store,
                                       maintain::BuildOptions{});
        });
        CHECK(threw, "embedder.dim()==0 must throw std::logic_error", "guard");
        CHECK(llm.call_count() == 0, "the dim guard must fire before any call", "guard");
    }

    // resolution 0 -> std::invalid_argument.
    {
        FakeEmbedder emb(2);
        FakeLLM llm({});
        NoopTreeStore store;
        maintain::BuildOptions opts;
        opts.resolution = 0.0F;
        const bool threw = throws_invalid_argument([&] {
            (void)maintain::build_tree({maintain::LeafInput{"fact"}}, emb, llm, store, opts);
        });
        CHECK(threw, "opts.resolution == 0 must throw std::invalid_argument", "guard");
        CHECK(llm.call_count() == 0, "the resolution guard must fire before any call", "guard");
    }

    // k_neighbors 0 -> std::invalid_argument.
    {
        FakeEmbedder emb(2);
        FakeLLM llm({});
        NoopTreeStore store;
        maintain::BuildOptions opts;
        opts.k_neighbors = 0;
        const bool threw = throws_invalid_argument([&] {
            (void)maintain::build_tree({maintain::LeafInput{"fact"}}, emb, llm, store, opts);
        });
        CHECK(threw, "opts.k_neighbors == 0 must throw std::invalid_argument", "guard");
        CHECK(llm.call_count() == 0, "the k_neighbors guard must fire before any call", "guard");
    }
}

// -----------------------------------------------------------------------------------
// Phase 3 (1): serial-vs-parallel parity — the parallel batch must leave a
// BYTE-IDENTICAL arena to the serial path (ADR-0015 §3). The circle corpus
// takes the batch path at BOTH level 0 (8 communities > 1) and level 1
// (4 communities > 1). Repeated iterations shake out scheduling nondeterminism.
// -----------------------------------------------------------------------------------
void run_parallel_parity() {
    const std::vector<maintain::LeafInput> leaves = make_circle_corpus();

    // The serial oracle (max_concurrency = 1 = the pre-concurrency path).
    const ParallelBuild serial = build_circle_tree(leaves, /*max_concurrency=*/1);

    // Structural pins proving the batch path ran: exactly 8 internal nodes
    // whose children are all leaves (the 8 level-0 communities), and a build
    // spanning at least 2 levels (8 level-1 nodes -> 4 -> root).
    std::size_t parents_over_leaves = 0;
    const std::size_t total = node_count(serial.result.tree);
    for (std::size_t i = 0; i < total; ++i) {
        const core::Node &n = serial.result.tree.node(static_cast<core::NodeId>(i));
        bool all_leaf_children = !n.is_leaf && !n.child_ids.empty();
        for (const core::NodeId child : n.child_ids) {
            all_leaf_children = all_leaf_children && serial.result.tree.node(child).is_leaf;
        }
        if (all_leaf_children) {
            ++parents_over_leaves;
        }
    }
    CHECK(parents_over_leaves == 8,
          "level 0 must recover the 8 clusters (> 1 communities -> batch path)", "parity");
    CHECK(serial.result.tree.node(serial.result.root).subtree_depth >= 2,
          "the build must span at least 2 levels", "parity");
    // 8 level-0 drafts + 4 level-1 drafts + 1 root draft (each parent in the
    // circle corpus is an in-budget reply -> exactly one call). Under ADR-0019
    // the level loop clusters by leaf-centroid: at level 2 the centroids are
    // means of multiple circle points, so the 4 level-1 communities merge
    // directly into one root (8 -> 4 -> 1) instead of the old post-summarize
    // shape (8 -> 4 -> 2 -> 1).
    CHECK(serial.llm_calls == 13, "the serial oracle must make exactly 13 calls", "parity");

    // Every parallel config must reproduce the serial arena BIT-EXACTLY and
    // make the same number of LLM calls; 5 iterations each shake out races.
    const std::size_t serial_calls = serial.llm_calls;
    for (const std::size_t concurrency : {std::size_t{2}, std::size_t{0}}) {
        for (int iter = 0; iter < 5; ++iter) {
            const ParallelBuild parallel = build_circle_tree(leaves, concurrency);
            CHECK(arenas_identical(serial.result.tree, parallel.result.tree),
                  "a parallel build must leave a byte-identical arena", "parity");
            CHECK(parallel.llm_calls == serial_calls,
                  "a parallel build must make the same number of LLM calls", "parity");
        }
    }
}

// -----------------------------------------------------------------------------------
// Phase 3 (2): failure parity — a mid-build LLM throw must surface the SAME
// exception type and message in serial and parallel builds, and a FAILED build
// must never reach the store (save_tree runs only after the level loop). The
// marker "L20" (cluster 2's leaf text) appears in exactly one community's
// prompt, so the same job throws regardless of scheduling.
// -----------------------------------------------------------------------------------
std::string expect_marker_failure(std::size_t max_concurrency) {
    const std::vector<maintain::LeafInput> leaves = make_circle_corpus();
    FakeEmbedder emb(2);
    for (std::size_t j = 0; j < 8; ++j) {
        const auto [x, y] = circle_point(j);
        for (std::size_t l = 0; l < 5; ++l) {
            emb.overrides["L" + std::to_string(j * 10 + l)] = {x, y};
        }
    }
    MarkerThrowLLM llm("L20");
    maintain::BuildOptions opts;
    opts.resolution = 1.0F;
    opts.k_neighbors = 8;
    opts.max_concurrency = max_concurrency;
    SaveFailTreeStore store;

    try {
        (void)maintain::build_tree(leaves, emb, llm, store, opts);
    } catch (const std::runtime_error &e) {
        return e.what();
    } catch (const std::exception &e) {
        // A NON-runtime_error escaping means persistence was reached (the save
        // spy) or a different contract broke — both must fail the parity CHECK.
        return std::string("unexpected exception type: ") + e.what();
    }
    return "";
}

void run_parallel_failure_parity() {
    const std::string serial_message = expect_marker_failure(/*max_concurrency=*/1);
    const std::string parallel_message = expect_marker_failure(/*max_concurrency=*/2);
    CHECK(serial_message == "marker-throw fake llm failure",
          "the serial build must surface the marker throw with its message", "failure parity");
    CHECK(parallel_message == serial_message,
          "the parallel build must throw the same type and message", "failure parity");
}

// -----------------------------------------------------------------------------------
// Phase 3 (3): explicit cap — max_concurrency = 4 with the content-deterministic
// fake must reproduce the serial oracle BIT-EXACTLY with the same LLM call count.
// -----------------------------------------------------------------------------------
void run_parallel_cap_four() {
    const std::vector<maintain::LeafInput> leaves = make_circle_corpus();
    const ParallelBuild serial = build_circle_tree(leaves, /*max_concurrency=*/1);
    const ParallelBuild capped = build_circle_tree(leaves, /*max_concurrency=*/4);
    CHECK(arenas_identical(serial.result.tree, capped.result.tree),
          "a capped parallel build must leave a byte-identical arena", "cap");
    CHECK(capped.llm_calls == serial.llm_calls,
          "a capped parallel build must make the same number of LLM calls", "cap");
}

// -----------------------------------------------------------------------------------
// Phase 3 (4): centroid-vs-draft discriminator — the circle corpus clusters by
// leaf-centroid (ADR-0019) into 8 -> 4 -> 1 (13 internal nodes, 13 LLM calls):
// at level 2 the centroids are means of adjacent circle points, which merge
// directly into one root. The old draft-embedding clustering (post-summarize
// echoes of single points) built 8 -> 4 -> 2 -> 1 (15 calls) instead — a
// DIFFERENT hierarchy, pinning the centroid behavior. This asserts the built
// hierarchy matches the centroid prediction.
// -----------------------------------------------------------------------------------
void run_centroid_discriminator() {
    const std::vector<maintain::LeafInput> leaves = make_circle_corpus();
    const ParallelBuild build = build_circle_tree(leaves, /*max_concurrency=*/1);
    const core::Tree &t = build.result.tree;

    CHECK(node_count(t) == 53, "8 clusters x 5 leaves + 13 internal = 53 nodes", "disc");
    CHECK(build.llm_calls == 13, "centroid clustering must make 13 LLM calls (8+4+1)", "disc");

    // 8 level-1 nodes, each holding exactly the 5 leaves of one cluster.
    std::size_t level1 = 0;
    for (std::size_t i = 0; i < node_count(t); ++i) {
        const core::Node &n = t.node(static_cast<core::NodeId>(i));
        if (!n.is_leaf && n.child_ids.size() == 5) {
            ++level1;
        }
    }
    CHECK(level1 == 8, "exactly 8 level-1 nodes with 5 leaf children each", "disc");

    // 4 level-2 nodes, each holding 2 level-1 children.
    std::size_t level2 = 0;
    for (std::size_t i = 0; i < node_count(t); ++i) {
        const core::Node &n = t.node(static_cast<core::NodeId>(i));
        if (!n.is_leaf && n.child_ids.size() == 2) {
            ++level2;
        }
    }
    CHECK(level2 == 4, "exactly 4 level-2 nodes with 2 children each", "disc");

    // The root holds the 4 level-2 nodes directly: 8 -> 4 -> 1, NOT the
    // draft-based 8 -> 4 -> 2 -> 1.
    CHECK(t.node(t.root()).child_ids.size() == 4,
          "the root must hold the 4 level-2 nodes directly (8->4->1)", "disc");
}

// -----------------------------------------------------------------------------------
// Phase 3 (5): centroid identity — the enabling identity of ADR-0019 end-to-end.
// After the deferred pass, for every internal node, own_embedding + fidelity
// equals the build-time centroid: the size-unweighted mean of the children's
// (own_embedding + fidelity), which is exactly the DP recurrence (ADR-0019
// "enabling identity"). Over a random corpus (FNV-fallback embeddings) with a
// content-deterministic fake LLM.
// -----------------------------------------------------------------------------------
void run_centroid_identity() {
    std::vector<maintain::LeafInput> leaves;
    leaves.reserve(40);
    for (int i = 0; i < 40; ++i) {
        leaves.push_back(maintain::LeafInput{"r" + std::to_string(i)});
    }
    FakeEmbedder emb(2);
    ContentFakeLLM llm;
    maintain::BuildOptions opts;
    opts.max_concurrency = 1;  // serial, deterministic
    NoopTreeStore store;
    const maintain::BuildResult res = maintain::build_tree(leaves, emb, llm, store, opts);

    std::size_t internal_checked = 0;
    const std::size_t n = node_count(res.tree);
    for (std::size_t i = 0; i < n; ++i) {
        const core::Node &node = res.tree.node(static_cast<core::NodeId>(i));
        if (node.is_leaf) {
            continue;
        }
        // The build-time centroid of P is the size-unweighted mean of its
        // children's (own_embedding + fidelity) — the exact DP recurrence.
        // Leaf children have empty fidelity (PERF 5: empty=zero).
        std::vector<float> centroid(2, 0.0F);
        for (const core::NodeId child : node.child_ids) {
            const core::Node &c = res.tree.node(child);
            centroid[0] += c.own_embedding.values[0] + (c.fidelity.empty() ? 0.0F : c.fidelity[0]);
            centroid[1] += c.own_embedding.values[1] + (c.fidelity.empty() ? 0.0F : c.fidelity[1]);
        }
        const float count = static_cast<float>(node.child_ids.size());
        centroid[0] /= count;
        centroid[1] /= count;
        std::vector<float> emb_plus_fid(2);
        emb_plus_fid[0] = node.own_embedding.values[0] + node.fidelity[0];
        emb_plus_fid[1] = node.own_embedding.values[1] + node.fidelity[1];
        CHECK(floats_approx(emb_plus_fid, centroid),
              "post-pass emb+fid must equal the build-time centroid (mean of children's emb+fid)",
              "centroid");
        ++internal_checked;
    }
    CHECK(internal_checked > 0, "the random corpus must produce internal nodes to check",
          "centroid");
}

// -----------------------------------------------------------------------------------
// Phase 3 (6): bottom-up ordering — the deferred pass summarizes level-by-level
// bottom-up (children levels before parent levels). With the serial oracle
// (max_concurrency = 1) the call order is deterministic; an order-tracking fake
// records each parent's arity (child count). The circle corpus's 8 -> 4 -> 1
// shape must summarize the 8 five-child level-1 nodes first, then the 4
// two-child level-2 nodes, then the 4-child root.
// -----------------------------------------------------------------------------------
void run_bottom_up_order() {
    const std::vector<maintain::LeafInput> leaves = make_circle_corpus();
    FakeEmbedder emb(2);
    for (std::size_t j = 0; j < 8; ++j) {
        const auto [x, y] = circle_point(j);
        for (std::size_t l = 0; l < 5; ++l) {
            emb.overrides["L" + std::to_string(j * 10 + l)] = {x, y};
        }
    }
    OrderTrackingLLM llm;
    maintain::BuildOptions opts;
    opts.resolution = 1.0F;
    opts.k_neighbors = 8;
    opts.max_concurrency = 1;  // serial oracle -> deterministic call order
    NoopTreeStore store;
    (void)maintain::build_tree(leaves, emb, llm, store, opts);

    const std::vector<std::size_t> expected = {5, 5, 5, 5, 5, 5, 5, 5, 2, 2, 2, 2, 4};
    CHECK(llm.child_counts() == expected,
          "the deferred pass must summarize bottom-up (8 five-child, 4 two-child, 1 four-child)",
          "order");
}

// -----------------------------------------------------------------------------------
// (7) singleton_carry_forward: two clusters (a0..a4 at [1,0], b0..b4 at [0,1])
// plus one isolated leaf s1 at [-1,0] (no positive-sim edge to either cluster). The
// singleton is CARRIED forward instead of force-merged (ADR-0020); when the
// degenerate guard builds the final root over the mixed set (two internals +
// one leaf), the leaf is WRAPPED into a 1-child internal node so the root's
// children stay homogeneous (Layer Invariant, ADR-0018 §1). The wrapper carries
// the leaf's text and embedding, zero fidelity, and is NEVER summarized (no LLM
// call).
// -----------------------------------------------------------------------------------
void run_singleton_carry_forward() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        FakeEmbedder emb(2);
        std::vector<maintain::LeafInput> leaves;
        for (int i = 0; i < 5; ++i) {
            const std::string t = "a" + std::to_string(i);
            emb.overrides[t] = {1.0F, 0.0F};
            leaves.push_back(maintain::LeafInput{t});
        }
        for (int i = 0; i < 5; ++i) {
            const std::string t = "b" + std::to_string(i);
            emb.overrides[t] = {0.0F, 1.0F};
            leaves.push_back(maintain::LeafInput{t});
        }
        emb.overrides["s1"] = {-1.0F, 0.0F};
        leaves.push_back(maintain::LeafInput{"s1"});
        emb.overrides["dA"] = {1.0F, 0.0F};
        emb.overrides["dB"] = {0.0F, 1.0F};
        emb.overrides["dRoot"] = {0.5F, 0.5F};
        FakeLLM llm({"dA", "dB", "dRoot"});

        maintain::BuildOptions opts;
        opts.resolution = 1.0F;
        opts.k_neighbors = 32;  // >= 10 -> complete graph on positive-sim pairs
        // The FakeLLM script is ORDER-scripted (dA before dB): pin the serial
        // path so the drafts land on the pinned nodes.
        opts.max_concurrency = 1;

        const maintain::BuildResult res = maintain::build_tree(leaves, emb, llm, store, opts);

        const core::NodeId root = res.root;
        CHECK(node_count(res.tree) == 15,
              "11 leaves + 2 level-1 + 1 wrapper + 1 root must be 15 nodes", "carry");
        CHECK(llm.call_count() == 3 && llm.remaining() == 0,
              "the two cluster drafts + the root draft must be consumed exactly (no wrapper call)",
              "carry");
        CHECK(res.tree.node(root).child_ids == std::vector<core::NodeId>({11, 12, 13}),
              "the root must hold the two level-1 nodes plus the wrapper", "carry");
        CHECK(res.tree.node(11).child_ids == std::vector<core::NodeId>({0, 1, 2, 3, 4}),
              "the first level-1 node must hold the [1,0] cluster", "carry");
        CHECK(res.tree.node(12).child_ids == std::vector<core::NodeId>({5, 6, 7, 8, 9}),
              "the second level-1 node must hold the [0,1] cluster", "carry");

        const core::Node &wrapper = res.tree.node(13);
        CHECK(!wrapper.is_leaf, "the wrapper must be an internal node", "carry");
        CHECK(wrapper.child_ids == std::vector<core::NodeId>({10}),
              "the wrapper must hold exactly the carried singleton leaf", "carry");
        CHECK(wrapper.text == "s1", "the wrapper must carry the leaf's text (never summarized)",
              "carry");
        CHECK(floats_approx(wrapper.fidelity, {0.0F, 0.0F}),
              "the wrapper must carry a zero fidelity", "carry");
        CHECK(floats_approx(wrapper.own_embedding.values, {-1.0F, 0.0F}),
              "the wrapper must carry the leaf's embedding", "carry");
        CHECK(wrapper.subtree_depth == 1, "the wrapper's subtree depth must be 1", "carry");

        CHECK(layer_invariant_holds(res.tree), "the Layer Invariant must hold", "carry");
        CHECK(all_leaves_reachable(res.tree, 11), "all 11 leaves must be reachable from the root",
              "carry");
        core::Tree mutable_tree = res.tree;
        CHECK(!throws_logic_error([&] { core::compute_fidelity_loss(mutable_tree, 2); }),
              "the canonical DP must not throw over the built arena", "carry");
        CHECK(res.tree.node(root).subtree_depth == 2,
              "the root's subtree depth must be 2 (root -> level-1/wrapper -> leaves)", "carry");
    }

    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(node_count(loaded) == 15, "the 15-node build must round-trip", "carry");
}

// -----------------------------------------------------------------------------------
// (8) pair_community: two leaves at [1,0] and [0.707,0.707] (cos = 0.707 > 0).
// Leiden merges the pair via the COMMUNITY LOOP: under this implementation's m
// convention (each undirected edge contributes twice to m), the merge gain for a
// 2-vertex single-edge graph is w/2 > 0, so the pair forms ONE internal node
// like any bigger community (ADR-0020); the old min_comm_size floor would have
// force-merged small communities into neighbors where any existed. The
// community-loop pair path is also exercised by
// run_singleton_carry_multilevel's level-2 pairs.
// -----------------------------------------------------------------------------------
void run_pair_community() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        FakeEmbedder emb(2);
        emb.overrides["p1"] = {1.0F, 0.0F};
        emb.overrides["p2"] = {0.707F, 0.707F};
        emb.overrides["ok"] = {0.85F, 0.35F};
        FakeLLM llm({"ok"});

        const maintain::BuildResult res =
            maintain::build_tree({maintain::LeafInput{"p1"}, maintain::LeafInput{"p2"}}, emb, llm,
                                 store, maintain::BuildOptions{});

        CHECK(node_count(res.tree) == 3, "2 leaves + 1 root must be 3 nodes", "pair");
        CHECK(!res.tree.node(res.root).is_leaf, "the root must be internal", "pair");
        CHECK(res.tree.node(res.root).child_ids == std::vector<core::NodeId>({0, 1}),
              "the root must hold the pair in arena order", "pair");
        CHECK(llm.call_count() == 1, "a pair community needs exactly one draft", "pair");
        CHECK(res.tree.node(res.root).subtree_depth == 1,
              "the root's subtree depth must be 1 (leaves below)", "pair");
        CHECK(layer_invariant_holds(res.tree), "the Layer Invariant must hold", "pair");
    }

    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(node_count(loaded) == 3, "the 3-node build must round-trip", "pair");
}

// -----------------------------------------------------------------------------------
// (9) all_singleton_root: two isolated leaves at [1,0] and [-1,0] (cos = -1,
// clamped to 0 -> no edge) — every community is a singleton, so the degenerate
// guard builds the final root over ALL current nodes. The current set is
// all-leaves -> NO wrapper (the wrapper exists only to keep a MIXED parent
// homogeneous).
// -----------------------------------------------------------------------------------
void run_all_singleton_root() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        FakeEmbedder emb(2);
        emb.overrides["x1"] = {1.0F, 0.0F};
        emb.overrides["x2"] = {-1.0F, 0.0F};
        emb.overrides["ok"] = {0.5F, 0.5F};
        FakeLLM llm({"ok"});

        const maintain::BuildResult res =
            maintain::build_tree({maintain::LeafInput{"x1"}, maintain::LeafInput{"x2"}}, emb, llm,
                                 store, maintain::BuildOptions{});

        CHECK(node_count(res.tree) == 3, "2 leaves + 1 degenerate root must be 3 nodes", "solo");
        CHECK(!res.tree.node(res.root).is_leaf, "the root must be internal", "solo");
        CHECK(res.tree.node(res.root).child_ids == std::vector<core::NodeId>({0, 1}),
              "the degenerate root must hold both isolated leaves", "solo");
        CHECK(llm.call_count() == 1, "the degenerate root needs exactly one draft", "solo");
        CHECK(res.tree.node(res.root).subtree_depth == 1,
              "the root's subtree depth must be 1 (leaves below)", "solo");
        CHECK(layer_invariant_holds(res.tree), "the Layer Invariant must hold", "solo");
    }

    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(node_count(loaded) == 3, "the 3-node build must round-trip", "solo");
}

// -----------------------------------------------------------------------------------
// (10) singleton_carry_multilevel: four clusters of 5 leaves at [1,0],
// [0.707,0.707], [0,1], [-0.707,0.707] (a path P4 of adjacent clusters) plus an
// isolated leaf s1 at [0,-1] (cos <= 0 with every cluster). The singleton is
// carried across TWO levels before the degenerate guard wraps it: 4 level-1
// parents + s1, then 2 level-2 pairs + s1, then the degenerate root over the
// two pairs + the wrapped s1. Leaves end up at NATURAL (varying) depths: s1 at
// depth 2, cluster leaves at depth 3.
// -----------------------------------------------------------------------------------
void run_singleton_carry_multilevel() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        FakeEmbedder emb(2);
        std::vector<maintain::LeafInput> leaves;
        const std::vector<std::pair<float, float>> cluster_points = {
            {1.0F, 0.0F}, {0.707F, 0.707F}, {0.0F, 1.0F}, {-0.707F, 0.707F}};
        for (std::size_t j = 0; j < cluster_points.size(); ++j) {
            for (int l = 0; l < 5; ++l) {
                const std::string t = "c" + std::to_string(j) + std::to_string(l);
                emb.overrides[t] = {cluster_points[j].first, cluster_points[j].second};
                leaves.push_back(maintain::LeafInput{t});
            }
        }
        emb.overrides["s1"] = {0.0F, -1.0F};
        leaves.push_back(maintain::LeafInput{"s1"});
        ContentFakeLLM llm;

        maintain::BuildOptions opts;
        opts.resolution = 1.0F;
        opts.k_neighbors = 32;     // >= 20 -> complete graph on positive-sim pairs
        opts.max_concurrency = 1;  // serial, deterministic

        const maintain::BuildResult res = maintain::build_tree(leaves, emb, llm, store, opts);

        const core::NodeId root = res.root;
        CHECK(node_count(res.tree) == 29,
              "21 leaves + 4 level-1 + 2 level-2 + 1 wrapper + 1 root must be 29 nodes", "multi");
        CHECK(llm.call_count() == 7,
              "4 level-1 drafts + 2 level-2 drafts + 1 root draft = 7 calls (no wrapper call)",
              "multi");
        CHECK(res.tree.node(root).subtree_depth == 3,
              "the root's subtree depth must be 3 (root -> pair -> parent -> leaves)", "multi");

        // The carried singleton s1 (leaf 20) sits at depth 2 (root -> wrapper ->
        // s1) while cluster leaves sit at depth 3: natural (varying) leaf depth.
        const core::Node &wrapper = res.tree.node(27);
        CHECK(!wrapper.is_leaf && wrapper.child_ids == std::vector<core::NodeId>({20}),
              "the wrapper must hold exactly the carried singleton leaf", "multi");
        CHECK(wrapper.subtree_depth == 1, "the wrapper's subtree depth must be 1", "multi");
        CHECK(wrapper.text == "s1", "the wrapper must carry the leaf's text (never summarized)",
              "multi");
        CHECK(floats_approx(wrapper.own_embedding.values, {0.0F, -1.0F}),
              "the wrapper must carry the leaf's embedding", "multi");

        CHECK(layer_invariant_holds(res.tree), "the Layer Invariant must hold", "multi");
        CHECK(all_leaves_reachable(res.tree, 21), "all 21 leaves must be reachable from the root",
              "multi");
        core::Tree mutable_tree = res.tree;
        CHECK(!throws_logic_error([&] { core::compute_fidelity_loss(mutable_tree, 2); }),
              "the canonical DP must not throw over the built arena", "multi");
    }

    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(node_count(loaded) == 29, "the 29-node build must round-trip", "multi");
}

// -----------------------------------------------------------------------------------
// (11) carried_internal_singleton: three clusters of 5 leaves — A at [1,0],
// B at [0.707,0.707] (cos 0.707), C at [-1,0] (isolated from both). Level 0
// yields 3 parents; at level 1 A and B merge (Leiden gain w/2 > 0 under this
// implementation's m convention) while C is a singleton community whose member
// is an INTERNAL node — the carried singleton is carried forward (ADR-0020).
// Level 2 has 2 centroids (AB at ~22.5°, C at 180°, cos < 0 -> no edge) -> 2
// singletons -> the degenerate guard builds the final root over the two
// INTERNAL children -> NO wrapper (all-internal children must not wrap; the
// wrapper exists only to keep a MIXED parent homogeneous).
// -----------------------------------------------------------------------------------
void run_carried_internal_singleton() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        FakeEmbedder emb(2);
        std::vector<maintain::LeafInput> leaves;
        const std::vector<std::pair<float, float>> cluster_points = {
            {1.0F, 0.0F}, {0.707F, 0.707F}, {-1.0F, 0.0F}};
        for (std::size_t j = 0; j < cluster_points.size(); ++j) {
            for (int l = 0; l < 5; ++l) {
                const std::string t = "c" + std::to_string(j) + std::to_string(l);
                emb.overrides[t] = {cluster_points[j].first, cluster_points[j].second};
                leaves.push_back(maintain::LeafInput{t});
            }
        }
        ContentFakeLLM llm;

        maintain::BuildOptions opts;
        opts.resolution = 1.0F;
        opts.k_neighbors = 32;     // >= 14 -> complete graph on positive-sim pairs
        opts.max_concurrency = 1;  // serial, deterministic

        const maintain::BuildResult res = maintain::build_tree(leaves, emb, llm, store, opts);

        const core::NodeId root = res.root;
        CHECK(node_count(res.tree) == 20,
              "15 leaves + 3 level-1 + 1 level-2 (AB) + 1 root must be 20 nodes", "carried");
        CHECK(llm.call_count() == 5,
              "3 level-1 drafts + 1 level-2 draft + 1 root draft = 5 calls (no wrapper call)",
              "carried");
        CHECK(res.tree.node(root).subtree_depth == 3,
              "the root's subtree depth must be 3 (root -> AB/C -> parents -> leaves)", "carried");

        // The root's children are the two INTERNAL nodes (the AB parent and the
        // carried C parent) — all-internal children must NOT wrap.
        CHECK(res.tree.node(root).child_ids == std::vector<core::NodeId>({18, 17}),
              "the root must hold the AB parent and the carried C parent (both internal)",
              "carried");
        CHECK(!res.tree.node(18).is_leaf && !res.tree.node(17).is_leaf,
              "both root children must be internal (no wrapper created)", "carried");
        CHECK(res.tree.node(18).child_ids == std::vector<core::NodeId>({15, 16}),
              "the AB parent must hold the A and B parents", "carried");
        CHECK(res.tree.node(17).child_ids == std::vector<core::NodeId>({10, 11, 12, 13, 14}),
              "the carried C parent must hold the C cluster leaves", "carried");

        CHECK(layer_invariant_holds(res.tree), "the Layer Invariant must hold", "carried");
        CHECK(all_leaves_reachable(res.tree, 15), "all 15 leaves must be reachable from the root",
              "carried");
        core::Tree mutable_tree = res.tree;
        CHECK(!throws_logic_error([&] { core::compute_fidelity_loss(mutable_tree, 2); }),
              "the canonical DP must not throw over the built arena", "carried");
    }

    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(node_count(loaded) == 20, "the 20-node build must round-trip", "carried");
}

// -----------------------------------------------------------------------------------
// (12) Mutation-driven calibration (ADR-0006 §1/§2a): build_tree ends with a
// baseline refresh — after a build into a REAL store, load_calibration_baselines
// returns the built tree's medians (not the (1.0, 1.0) defaults).
// -----------------------------------------------------------------------------------
void run_build_refreshes_baselines() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        FakeEmbedder emb(2);
        for (const char *t : {"L1", "L2", "L3"}) {
            emb.overrides[t] = {1.0F, 0.0F};
        }
        emb.overrides["root draft"] = {1.0F, 0.0F};
        FakeLLM llm({"root draft"});

        const maintain::BuildResult res = maintain::build_tree(
            {maintain::LeafInput{"L1"}, maintain::LeafInput{"L2"}, maintain::LeafInput{"L3"}}, emb,
            llm, store, maintain::BuildOptions{});

        CHECK(node_count(res.tree) == 4, "the 4-node build must succeed first", "calib-build");

        // The built tree has ONE internal node (the root over three identical
        // leaves): its fidelity/loss are 0, so the refreshed medians are (0, 0) —
        // the tree's medians, NOT the (1.0, 1.0) defaults.
        const auto stored = store.load_calibration_baselines();
        CHECK(std::fabs(static_cast<double>(stored)) <= kTol &&
                  std::fabs(static_cast<double>(stored)) <= kTol,
              "the build's end-of-pass refresh must persist the tree's medians (0, 0)",
              "calib-build");
    }
}

}  // namespace

int main() {
    run_zero_leaves();
    run_one_leaf();
    run_three_leaves_single_root();
    run_two_clusters_multi_level();
    run_flat_category();
    run_guards();
    run_parallel_parity();
    run_parallel_failure_parity();
    run_parallel_cap_four();
    run_centroid_discriminator();
    run_centroid_identity();
    run_bottom_up_order();
    run_singleton_carry_forward();
    run_pair_community();
    run_all_singleton_root();
    run_singleton_carry_multilevel();
    run_carried_internal_singleton();
    run_build_refreshes_baselines();

    if (g_failures == 0) {
        std::printf("setr-maintain-build-tree-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-maintain-build-tree-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
